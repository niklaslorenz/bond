# Intentionally empty. Do NOT re-export `base` or subsystem modules here:
# `bond.conversation.types` imports `bond.subsystems.ems.conversation_metadata`
# (a leaf module), and `bond.capabilities.types` imports conversation —
# re-exporting modules that import `bond.capabilities` would create a cycle.
# For the same reason, `bond/subsystems/ems/__init__.py` must stay empty.
