# Reloading a persona with `self_reload`

The builtin **`self`** toolset provides the no-argument `self_reload` tool. It is
opt-in, like the other builtin toolsets:

```json
{
  "toolsets": ["file", "self"]
}
```

When the model calls `self_reload`, the current tool-call batch finishes first.
Before the next generation, Bond then:

- clears cached persona configuration;
- rebuilds the active persona from disk, even if its ID is unchanged;
- reloads its providers, prompts, toolsets, and active skills; and
- preserves the conversation, including the `self_reload` tool result.

If reloading fails, Bond emits an error event and keeps the current persona
active. Multiple reload requests in one batch coalesce into a single reload of
the latest on-disk configuration.

`self_reload` reloads **configuration, not Python modules**. Framework or tool
code changes still require an application restart. Installing the `self_reload`
tool itself also requires one restart; subsequent persona-only changes can use
the tool without restarting.
