#pragma once
#include <cstdint>

// Plain float arrays keep the Python/C ABI independent of CUDA float4 alignment.
struct HycCommand {
    float base_position[3], base_quaternion[4], target_deg[4];
    int cutting;
};
struct HycInstrumentFeedback {
    float angle_deg[4], target_deg[4], velocity_deg_s[4];
    float base[16], commanded[6][16], actual[6][16];
    float commanded_gap, actual_gap, drive_target[3], actual_hinge[3];
};
struct HycFeedback {
    std::uint32_t abi_version, substeps;
    float time_s;
    int error;
    HycInstrumentFeedback instruments[2];
};
static_assert(sizeof(HycCommand)==48,"HYC command ABI");
static_assert(sizeof(HycInstrumentFeedback)==912,"HYC instrument feedback ABI");
static_assert(sizeof(HycFeedback)==1840,"HYC feedback ABI");
extern "C" int xpbd_hyc_init(const void*,int,const HycCommand*,float);
extern "C" int xpbd_hyc_submit(const HycCommand*);
extern "C" int xpbd_hyc_read(HycFeedback*);
extern "C" int xpbd_hyc_validate_frame(float);
extern "C" void xpbd_hyc_shutdown();
