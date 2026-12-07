"""One motion-command ingress; submission never advances instruments or time."""
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from HYC.senario_control.external_io.json_io import decode_json
from HYC.senario_control.external_io.motion_input import BASE_FIELDS, VELOCITY_FIELDS, normalize_motion_input


def _copy_commands(commands):
    return {name: dict(commands[name]) for name in ("grasper", "scissors")}


def _readonly_commands(commands):
    return MappingProxyType({name: MappingProxyType(dict(section)) for name, section in commands.items()})


@dataclass(frozen=True)
class InputReceipt:
    """Accepted submission, with a detached summary; it is not a physics frame."""
    sequence: int
    accepted_fields: tuple[str, ...]
    normalized: dict


@dataclass(frozen=True)
class InputSnapshot:
    """Read-only checkpoint belonging to one input context."""
    context: object
    commands: Mapping
    cutting: bool | None
    sequence: int


class InputContext:
    """Own pending commands and limits, without instruments, a clock or a DLL.

    A session and its driver share this object. It is single-owner, not a
    concurrent submission queue. Closing it invalidates previously held handles.
    """

    def __init__(self, configs):
        if set(configs) != {"grasper", "scissors"}:
            raise ValueError("InputContext requires grasper and scissors configurations")
        self.configs = MappingProxyType(dict(configs))
        self._commands = {"grasper": {}, "scissors": {}}
        self._cutting = None
        self._sequence = 0
        self._closed = False

    def require_open(self):
        if self._closed:
            raise RuntimeError("Motion input context is closed")

    @property
    def pending_snapshot(self):
        """Detached read-only pending fields for controls and diagnostics."""
        self.require_open()
        result = dict(_readonly_commands(self._commands))
        if self._cutting is not None:
            result["is_cutting"] = self._cutting
        return MappingProxyType(result)

    def snapshot(self):
        self.require_open()
        return InputSnapshot(self, _readonly_commands(self._commands), self._cutting, self._sequence)

    def restore(self, snapshot):
        self.require_open()
        if not isinstance(snapshot, InputSnapshot) or snapshot.context is not self:
            raise ValueError("Checkpoint belongs to another motion input context")
        self._commands = _copy_commands(snapshot.commands)
        self._cutting, self._sequence = snapshot.cutting, snapshot.sequence

    def preview(self, payload):
        """Validate and merge without submitting; used by legacy prepare()."""
        self.require_open()
        decoded = decode_json(payload) if isinstance(payload, str) else payload
        normalized = normalize_motion_input(decoded, configs=self.configs)
        commands = _copy_commands(self._commands)
        for name in ("grasper", "scissors"):
            section = normalized.get(name, {})
            for pose_field, velocity_field in zip(BASE_FIELDS, VELOCITY_FIELDS):
                if pose_field in section:
                    commands[name].pop(velocity_field, None)
                if velocity_field in section:
                    commands[name].pop(pose_field, None)
            commands[name].update(section)
        return commands, normalized.get("is_cutting", self._cutting), normalized

    def _submit(self, payload):
        commands, cutting, normalized = self.preview(payload)
        fields = tuple(
            f"{name}.{field}" for name in ("grasper", "scissors")
            for field in normalized.get(name, {})
        ) + (("is_cutting",) if "is_cutting" in normalized else ())
        summary = {name: dict(value) if isinstance(value, Mapping) else value for name, value in normalized.items()}
        receipt = InputReceipt(self._sequence + 1, fields, summary)
        self._commands, self._cutting = commands, cutting
        self._sequence = receipt.sequence
        return receipt

    def consume(self):
        """Acknowledge a successful frame, retaining persistent velocities."""
        self.require_open()
        self._commands = {
            name: {field: value for field, value in section.items() if field in VELOCITY_FIELDS}
            for name, section in self._commands.items()
        }
        self._cutting = None

    def close(self):
        self._commands = {"grasper": {}, "scissors": {}}
        self._cutting = None
        self._closed = True


def input_motion(receiver, payload):
    """Atomically stage one Mapping or strict JSON command on an existing receiver.

    Mapping input never uses JSON or file IO. This function does not call step,
    change actual coordinates, create a session, or dispatch a native command.
    """
    context = getattr(receiver, "input_context", None)
    if not isinstance(context, InputContext):
        raise ValueError("Receiver must expose a motion InputContext")
    context.require_open()
    return context._submit(payload)
