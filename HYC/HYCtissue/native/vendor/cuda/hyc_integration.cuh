#pragma once
#include "hyc_api.h"
#include "HYC_movecontrol/joints.cuh"
#include "HYC_movecontrol/scene_input.cuh"

// Included after the original tool and pressure-blade definitions in xpbd_solver.cu.
// HYC owns control coordinates only. The existing CoupledTool instances remain
// the unique actual states read and modified by all tissue/contact iterations.
namespace hyc = hyc_movecontrol;
struct HycControl {
    hyc::InstrumentConfig config;
    hyc::JointState joints[hyc::JointCount];
    hyc::Transform base;
    float4 quaternion, frame_quaternion;
    float3 frame_position;
    hyc::LinkPoses commanded;
};
struct HycTargets {
    XpbdToolState target[2], accepted[2];
    int status[2];
};
static HycControl* d_hycControl=nullptr;
static hyc::InstrumentCommand* d_hycCommands=nullptr;
static HycTargets* d_hycTargets=nullptr;
static HycFeedback* d_hycFeedback=nullptr;
static hyc::InstrumentConfig h_hycConfigs[2]={};
static hyc::InstrumentCommand h_hycCommands[2]={};
static XpbdToolState h_hycInitial[2]={};
static bool g_hycEnabled=false;
static float g_hycFrameDt=0, g_hycPreloadCm=0;
static double g_hycTime=0;
static std::uint32_t g_hycSubsteps=0;

__host__ __device__ inline float4 hycQuaternion(float4 q){
    float scale=fmaxf(fmaxf(fabsf(q.x),fabsf(q.y)),fmaxf(fabsf(q.z),fabsf(q.w)));
    q.x/=scale;q.y/=scale;q.z/=scale;q.w/=scale;
    float inv=1.f/sqrtf(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w);
    return make_float4(q.x*inv,q.y*inv,q.z*inv,q.w*inv);
}
__device__ inline float4 hycSlerp(float4 a,float4 b,float t){
    float dot=a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
    if(dot<0){b=make_float4(-b.x,-b.y,-b.z,-b.w);dot=-dot;}
    float u=1-t,v=t;
    if(dot<.9995f){
        float angle=acosf(hyc::clamp(dot,-1,1)),inverse=1.f/sinf(angle);
        u=sinf((1-t)*angle)*inverse;v=sinf(t*angle)*inverse;
    }
    return hycQuaternion(make_float4(a.x*u+b.x*v,a.y*u+b.y*v,a.z*u+b.z*v,a.w*u+b.w*v));
}
__global__ void k_HycInitialize(HycControl* controls,const hyc::InstrumentConfig* configs,
                                const hyc::InstrumentCommand* commands){
    int i=threadIdx.x;if(i>=2)return;
    HycControl c={};c.config=configs[i];c.quaternion=hycQuaternion(commands[i].base_quaternion_xyzw);
    c.base=hyc::quaternionTransform(commands[i].base_position_cm,c.quaternion);
    c.frame_quaternion=c.quaternion;c.frame_position=c.base.position;
    for(int j=0;j<hyc::JointCount;j++)c.joints[j]={configs[i].joints[j].initial_deg,commands[i].target_deg[j],0};
    c.commanded=hyc::forwardKinematics(c.base,c.joints,c.config);controls[i]=c;
}
__global__ void k_HycAdvance(HycControl* controls,const hyc::InstrumentCommand* commands,
    HycTargets* result,const CoupledTool* grasper,const CoupledTool* scissors,float h,float fraction,int first,float preload){
    int i=threadIdx.x;if(i>=2)return;
    HycControl next=controls[i];const auto command=commands[i];
    if(first){next.frame_position=next.base.position;next.frame_quaternion=next.quaternion;}
    next.quaternion=hycSlerp(next.frame_quaternion,hycQuaternion(command.base_quaternion_xyzw),fraction);
    float3 position=next.frame_position*(1-fraction)+command.base_position_cm*fraction;
    next.base=hyc::quaternionTransform(position,next.quaternion);
    for(int j=0;j<hyc::JointCount;j++){
        next.joints[j].target_deg=command.target_deg[j];hyc::advanceJoint(next.joints[j],next.config.joints[j],h);
    }
    next.commanded=hyc::forwardKinematics(next.base,next.joints,next.config);
    if(!hyc::validTransform(next.commanded.yaw)||!hyc::validTransform(next.commanded.upper_jaw)||
       !hyc::validTransform(next.commanded.lower_jaw)||!hyc::finite(next.commanded.gap_cm)){
        result->status[i]=hyc::InvalidCommand;return;
    }
    XpbdToolState target=hyc::toolPose(next.commanded,next.config);
    target.jawGap=fminf(target.jawGap,next.config.max_gap_cm);
    const CoupledTool* actual=i?scissors:grasper;
    result->accepted[i]=actual&&actual->initialized?actual->pose:target;
    if(i){
        if(actual&&actual->initialized){
            float3 travel=target.jawHinge-actual->pose.jawHinge;float distance=len3(travel);
            if(distance>preload)target=shiftTool(target,travel*(preload/distance)-travel);
        }
        // Preserve the native scissors' contact proxy; the full HYC shaft chain
        // is retained separately in the commanded/actual render transforms.
        target.shaftA=target.shaftB=target.jawMid=target.jawHinge;
        target.shaftR=next.config.scissors_radius_cm;
    }
    controls[i]=next;result->target[i]=target;result->status[i]=hyc::Ok;
}
__global__ void k_HycPredict(CoupledTool* body,const HycTargets* targets,int i,XpbdToolState initial,
    float h,float mass,float stiffness,float damping,float maxTravel,float jawMass,float jawStiffness,
    float jawDamping,float jawSpeed,int guided){
    const XpbdToolState target=targets->target[i];
    predictToolNative(body,target,initial,h,mass,stiffness,damping,maxTravel,
                      jawMass,jawStiffness,jawDamping,jawSpeed,target.jawHinge,target.jawGap,guided);
}
__device__ inline void hycMatrix(const hyc::Transform& t,float* m){
    m[0]=t.x.x;m[1]=t.y.x;m[2]=t.z.x;m[3]=t.position.x;
    m[4]=t.x.y;m[5]=t.y.y;m[6]=t.z.y;m[7]=t.position.y;
    m[8]=t.x.z;m[9]=t.y.z;m[10]=t.z.z;m[11]=t.position.z;
    m[12]=m[13]=m[14]=0;m[15]=1;
}
__device__ inline void hycMatrices(const hyc::LinkPoses& p,float m[6][16]){
    hycMatrix(p.shaft,m[0]);hycMatrix(p.roll,m[1]);hycMatrix(p.pitch,m[2]);
    hycMatrix(p.yaw,m[3]);hycMatrix(p.upper_jaw,m[4]);hycMatrix(p.lower_jaw,m[5]);
}
__global__ void k_HycFeedback(const HycControl* controls,const HycTargets* targets,
    const CoupledTool* grasper,const CoupledTool* scissors,HycFeedback* output){
    int i=threadIdx.x;if(i>=2)return;
    const auto& c=controls[i];const CoupledTool* body=i?scissors:grasper;
    XpbdToolState actual=body&&body->initialized?body->pose:targets->target[i];
    hyc::LinkPoses p=hyc::forwardKinematics(c.base,c.joints,c.config,actual.jawGap);
    hyc::translateLinks(p,actual.jawHinge-p.yaw.position);
    auto& out=output->instruments[i];
    for(int j=0;j<hyc::JointCount;j++){
        out.angle_deg[j]=c.joints[j].angle_deg;out.target_deg[j]=c.joints[j].target_deg;
        out.velocity_deg_s[j]=c.joints[j].velocity_deg_s;
    }
    hycMatrix(c.base,out.base);hycMatrices(c.commanded,out.commanded);hycMatrices(p,out.actual);
    out.commanded_gap=c.commanded.gap_cm;out.actual_gap=actual.jawGap;
    out.drive_target[0]=targets->target[i].jawHinge.x;out.drive_target[1]=targets->target[i].jawHinge.y;out.drive_target[2]=targets->target[i].jawHinge.z;
    out.actual_hinge[0]=actual.jawHinge.x;out.actual_hinge[1]=actual.jawHinge.y;out.actual_hinge[2]=actual.jawHinge.z;
}
extern "C" void xpbd_hyc_shutdown(){
    g_hycEnabled=false;
    cudaFree(d_hycControl);d_hycControl=nullptr;cudaFree(d_hycCommands);d_hycCommands=nullptr;
    cudaFree(d_hycTargets);d_hycTargets=nullptr;cudaFree(d_hycFeedback);d_hycFeedback=nullptr;
    g_hycSubsteps=0;g_hycTime=0;g_hycFrameDt=0;
}
static hyc::InstrumentCommand hycCommand(const HycCommand& c){
    hyc::InstrumentCommand out={};
    out.base_position_cm=mkf3(c.base_position[0],c.base_position[1],c.base_position[2]);
    out.base_quaternion_xyzw=make_float4(c.base_quaternion[0],c.base_quaternion[1],c.base_quaternion[2],c.base_quaternion[3]);
    for(int j=0;j<hyc::JointCount;j++)out.target_deg[j]=c.target_deg[j];out.cutting=c.cutting;return out;
}
extern "C" int xpbd_hyc_submit(const HycCommand* input){
    if(!g_hycEnabled)return XPBD_ERR_NOT_READY;
    if(!input)return XPBD_ERR_BAD_ARG;
    hyc::InstrumentCommand commands[2]={hycCommand(input[0]),hycCommand(input[1])};
    for(int i=0;i<2;i++)if(!hyc::validCommand(commands[i],h_hycConfigs[i]))return XPBD_ERR_BAD_ARG;
    cudaError_t e=cudaMemcpy(d_hycCommands,commands,sizeof(commands),cudaMemcpyHostToDevice);
    if(e!=cudaSuccess)return -(int)e;
    h_hycCommands[0]=commands[0];h_hycCommands[1]=commands[1];return 0;
}
extern "C" int xpbd_hyc_init(const void* bytes,int size,const HycCommand* initial,float preload){
    if(!g_bound||!g_toolArmed||!g_scissorsMode||!g_blade.enabled||g_hycEnabled)return XPBD_ERR_BAD_ARG;
    if(!bytes||!initial||size!=sizeof(hyc::SceneInput)||!std::isfinite(preload)||preload<0)return XPBD_ERR_BAD_ARG;
    hyc::SceneInput input={};memcpy(&input,bytes,sizeof(input));float h=0;
    if(hyc::sceneSubstep(input,h)!=hyc::Ok||input.substeps!=g_p.numSubsteps)return XPBD_ERR_BAD_ARG;
    hyc::InstrumentConfig configs[2]={};hyc::InstrumentCommand commands[2]={hycCommand(initial[0]),hycCommand(initial[1])};
    for(int i=0;i<2;i++){
        if(hyc::configFromSceneInput(configs[i],input.instruments[i])!=hyc::Ok||
           !hyc::validCommand(commands[i],configs[i])||configs[i].scissors!=(i==1))return XPBD_ERR_BAD_ARG;
        if(configs[i].opening.opening_speed_multiplier!=4.f)return XPBD_ERR_BAD_ARG;
    }
    cudaError_t e=allocateBlade();
    hyc::InstrumentConfig* deviceConfigs=nullptr;
    if(e==cudaSuccess)e=cudaMalloc(&d_hycControl,2*sizeof(HycControl));
    if(e==cudaSuccess)e=cudaMalloc(&d_hycCommands,sizeof(commands));
    if(e==cudaSuccess)e=cudaMalloc(&d_hycTargets,sizeof(HycTargets));
    if(e==cudaSuccess)e=cudaMalloc(&d_hycFeedback,sizeof(HycFeedback));
    if(e==cudaSuccess)e=cudaMalloc(&deviceConfigs,sizeof(configs));
    if(e==cudaSuccess)e=cudaMemcpy(deviceConfigs,configs,sizeof(configs),cudaMemcpyHostToDevice);
    if(e==cudaSuccess)e=cudaMemcpy(d_hycCommands,commands,sizeof(commands),cudaMemcpyHostToDevice);
    if(e==cudaSuccess){
        cudaMemset(d_hycTargets,0,sizeof(HycTargets));cudaMemset(d_hycFeedback,0,sizeof(HycFeedback));
        k_HycInitialize<<<1,2>>>(d_hycControl,deviceConfigs,d_hycCommands);e=cudaGetLastError();
    }
    cudaFree(deviceConfigs);
    if(e!=cudaSuccess){xpbd_hyc_shutdown();return -(int)e;}
    for(int i=0;i<2;i++){h_hycConfigs[i]=configs[i];h_hycCommands[i]=commands[i];}
    h_hycInitial[0]=g_tool;h_hycInitial[1]=g_bladeInitial;
    g_hycEnabled=true;g_hycFrameDt=input.frame_dt_s;g_hycPreloadCm=preload;return 0;
}
extern "C" int xpbd_hyc_validate_frame(float dt){
    return g_hycEnabled&&fabsf(dt-g_hycFrameDt)>1e-6f*fmaxf(dt,g_hycFrameDt)?XPBD_ERR_BAD_DT:0;
}
static int hycAdvance(float h,float fraction,bool first,HycTargets& packet){
    k_HycAdvance<<<1,2>>>(d_hycControl,d_hycCommands,d_hycTargets,d_coupledTool,d_bladeBody,h,fraction,first,g_hycPreloadCm);
    cudaError_t e=cudaGetLastError();if(e!=cudaSuccess)return -(int)e;
    // Small native bookkeeping readback keeps the existing host-side grasp latch,
    // CCD metadata and graph invalidation correct. Prediction consumes the DEVICE
    // targets directly; there is no Python transfer between physical substeps.
    e=cudaMemcpy(&packet,d_hycTargets,sizeof(packet),cudaMemcpyDeviceToHost);if(e!=cudaSuccess)return -(int)e;
    if(packet.status[0]||packet.status[1])return XPBD_ERR_BAD_ARG;
    g_tool=packet.accepted[0];
    int rc=xpbd_set_tool(&packet.target[0]);if(rc)return rc;
    XpbdScissorsState scissors=g_scissors;
    scissors.hinge=packet.target[1].jawHinge;scissors.axis=packet.target[1].jawAxis;
    scissors.normal=packet.target[1].jawNormal;scissors.gap=packet.target[1].jawGap;
    scissors.cutting=h_hycCommands[1].cutting;
    rc=xpbd_set_scissors(&scissors);if(rc)return rc;
    g_hycSubsteps++;g_hycTime+=h;return 0;
}
extern "C" int xpbd_hyc_read(HycFeedback* output){
    if(!g_hycEnabled)return XPBD_ERR_NOT_READY;if(!output)return XPBD_ERR_BAD_ARG;
    k_HycFeedback<<<1,2>>>(d_hycControl,d_hycTargets,d_coupledTool,d_bladeBody,d_hycFeedback);
    cudaError_t e=cudaGetLastError();if(e!=cudaSuccess)return -(int)e;
    e=cudaMemcpy(output,d_hycFeedback,sizeof(*output),cudaMemcpyDeviceToHost);if(e!=cudaSuccess)return -(int)e;
    output->abi_version=1;output->substeps=g_hycSubsteps;output->time_s=(float)g_hycTime;output->error=0;return 0;
}
