import asyncio
import logging
import os
import shlex
import subprocess
from argparse import Namespace, _SubParsersAction
from pathlib import Path

from returns.result import Failure
from textual.notifications import SeverityLevel

from bond.behaviours.async_turn import TYPE_CHECKING
from bond.command_parser import CommandArgumentParser
from bond.conversation.conversation import Conversation
from bond.runtime import BondRuntime
from bond.skill import (
    effective_active_skills,
    effective_available_skills,
    prune_active_skills,
)
from bond.tui.widgets.skills_popup import SkillInfo

if TYPE_CHECKING:
    from bond.tui.app import BondTui

logger = logging.getLogger(__name__)


class TuiCommandHandler:

    def __init__(
        self,
        app: "BondTui",
        save_on_quit: bool,
        runtime: BondRuntime | None = None,
    ):
        self._app = app
        self._runtime = runtime or BondRuntime.get_instance()
        conversation_base_path = self._runtime.get_conversations_path()
        assert conversation_base_path is not None
        self._conversation_base_path = conversation_base_path
        data_path = self._runtime.get_cache_path()
        assert data_path is not None
        self._data_path = data_path
        self._save_on_quit = save_on_quit

        self._parser = CommandArgumentParser(exit_on_error=False)
        self._subparsers = self._parser.add_subparsers(
            title="command", parser_class=CommandArgumentParser
        )
        self._build_parser(self._subparsers)

    async def __call__(self, cmd: str) -> bool:
        return await self.handle(cmd)

    def _save_conversation(self, conversation: Conversation):
        if conversation.name and conversation.storage_path:
            conversation.save()

    def _save_last_conversation(self, conversation: Conversation):
        conversation.save_as("last-conv", self._data_path)

    async def _save_and_stop(self, immediate: bool, save: bool):
        logger.debug("Saving")
        conversation = self._app.current_conversation
        if save:
            async with self._app.agent_loop.pause():
                self._save_conversation(conversation)
                logger.debug("Saved conversation")
                self._save_last_conversation(conversation)
                logger.debug("Saved as last conversation")
        logger.debug("Stopping application")
        await self._app.stop(immediate)

    async def _load_conversation_interactive(self, base_path: Path):
        async with self._app.action_lock:
            result = await self._app.select_conversation(
                self._list_conversations(base_path)
            )
            logger.debug(f"Selected conversation: {result}")
            if isinstance(result, Failure):
                return False
            name = result.unwrap()
            if name == None:
                return True
            if not Conversation.exists(name, base_path):
                self._notify(f"Error: unable to find conversation: {name}")
                return True
            async with self._app.agent_loop.pause():
                if self._save_on_quit:
                    self._save_conversation(self._app.current_conversation)
                conversation = Conversation.load(name, base_path)
                conversation._data_path = base_path
                await self._app.agent_loop.set_conversation(conversation)
                await self._app.chat_view.sync(self._app.current_conversation)
                self._app.chat_view.status_bar.set_persona(
                    self._app.agent_loop.persona.name
                )

    async def _load_conversation_by_name(self, name: str, base_path: Path) -> bool:
        if not Conversation.exists(name, base_path):
            self._notify(f"Error: unable to find conversation: {name}")
            return True
        async with self._app.agent_loop.pause():
            if self._save_on_quit:
                self._save_conversation(self._app.current_conversation)
            conversation = Conversation.load(name, base_path)
            conversation._data_path = base_path
            await self._app.agent_loop.set_conversation(conversation)
            await self._app.chat_view.sync(self._app.current_conversation)
            self._app.chat_view.status_bar.set_persona(
                self._app.agent_loop.persona.name
            )
        return True

    # Command Callbacks

    async def quit(self, args: Namespace) -> bool:
        logger.debug(f"Quitting with saving: {self._save_on_quit}")
        self._app.schedule(self._save_and_stop(args.force, self._save_on_quit))
        return True

    async def save(self, args: Namespace) -> bool:
        if not self._app.is_idle:
            return False
        async with self._app.agent_loop.pause():
            conv = self._app.current_conversation
            if args.name is not None:
                conv.move_to(args.name, self._conversation_base_path)
            else:
                if conv.name is None or conv._data_path is None:
                    self._notify("Please specify a name for the conversation")
                    return True
                conv.save_as(conv.name, self._conversation_base_path)
            if self._save_on_quit:
                self._save_last_conversation(conv)
        self._notify(f"Saved as '{conv.name}'")
        return True

    async def load(self, args: Namespace) -> bool:
        if not self._app.is_idle:
            return False
        name: str | None = args.name
        if self._conversation_base_path is None:
            self._notify("Conversation loading is not supported")
            return True
        if name is None:
            logger.debug(
                "No name provided for load command. Launching interactive load prompt"
            )
            self._app.schedule(
                self._load_conversation_interactive(self._conversation_base_path)
            )
            return True
        return await self._load_conversation_by_name(name, self._conversation_base_path)

    async def lsave(self, args: Namespace) -> bool:
        if not self._app.is_idle:
            return False
        local_path = self._runtime.get_local_conversations_path()
        if local_path is None:
            self._notify(
                "Local saving can't be done without a `.bond` directory",
                severity="warning",
            )
            return True
        async with self._app.agent_loop.pause():
            conv = self._app.current_conversation
            if args.name is not None:
                conv.move_to(args.name, local_path)
            else:
                if conv.name is None:
                    self._notify("Please specify a name for the conversation")
                    return True
                conv.save_as(conv.name, local_path)
        self._notify(f"Saved locally as '{conv.name}' in {local_path}")
        return True

    async def lload(self, args: Namespace) -> bool:
        if not self._app.is_idle:
            return False
        local_path = self._runtime.get_local_conversations_path()
        if local_path is None:
            self._notify(
                "Local loading can't be done without a `.bond` directory",
                severity="warning",
            )
            return True
        name: str | None = args.name
        if name is None:
            logger.debug(
                "No name provided for lload command. Launching interactive load prompt"
            )
            self._app.schedule(self._load_conversation_interactive(local_path))
            return True
        return await self._load_conversation_by_name(name, local_path)

    async def new(self, args: Namespace) -> bool:
        logger.debug("Creating new conversation")
        if not self._app.is_idle:
            logger.debug("Agent is busy")
            return False
        async with self._app.agent_loop.pause():
            if self._save_on_quit:
                logger.debug("Saving current conversation")
                self._save_conversation(self._app.current_conversation)
            logger.debug("Setting up new conversation")
            await self._app.agent_loop.set_conversation(Conversation(persona=args.to))
            logger.debug("Synchronizing chat log")
            await self._app.chat_view.sync(self._app.current_conversation)
            logger.debug("Setting persona")
            self._app.chat_view.status_bar.set_persona(
                self._app.agent_loop.persona.name
            )
            logger.debug("Finished setting up new conversation")
        return True

    async def forget(self, args: Namespace) -> bool:
        self._app.schedule(self._save_and_stop(args.force, False))
        return True

    async def remember(self, args: Namespace) -> bool:
        self._app.schedule(self._save_and_stop(args.force, True))
        return True

    async def to(self, args: Namespace) -> bool:
        if not self._app.is_idle:
            return False
        persona_name: str = args.name
        if persona_name not in self._runtime.list_personas():
            self._notify(f"'{persona_name}' is not a valid persona")
            return False
        async with self._app.agent_loop.pause():
            await self._app.agent_loop.set_persona(persona_name)
            self._app.chat_view.status_bar.set_persona(
                self._app.agent_loop.persona.name
            )
        return True

    async def delete(self, args: Namespace) -> bool:
        if not self._app.is_idle:
            return False
        n: int = args.n
        if n < 0:
            self._notify(
                "Please specify a positive number for how many turns to delete"
            )
            return True
        async with self._app.agent_loop.pause():
            conversation = self._app.current_conversation
            conversation.delete_turns(n)
            await self._app.chat_view.sync(conversation)
        return True

    async def summarize(self, _: Namespace) -> bool:
        if not self._app.is_idle:
            return False
        result = await self._app.agent_loop.summarize()
        if isinstance(result, Failure):
            self._notify(result.failure())
        return True

    async def get_name(self, _: Namespace) -> bool:
        self._notify(self._app.current_conversation.name or "<unnamed>")
        return True

    async def detach(self, _: Namespace) -> bool:
        if not self._app.is_idle:
            return False
        async with self._app.agent_loop.pause():
            if self._app.current_conversation.name is None:
                self._notify("Conversation is not attached to any name")
                return True
            self._app.current_conversation.name = None
        self._notify("Detached conversation")
        return True

    async def skills(self, _: Namespace) -> bool:
        if not self._app.is_idle:
            return False
        # The popup waits for TUI events (keys, clicks) to resolve, so it must
        # run as its own task — awaiting it here would block the command event
        # and freeze the UI (same reason `load` schedules its interactive task).
        self._app.schedule(self._manage_skills_interactive())
        return True

    async def _manage_skills_interactive(self):
        async with self._app.action_lock:
            if not self._app.is_idle:
                return
            conversation = self._app.current_conversation
            persona = self._app.agent_loop.persona
            infos: list[SkillInfo] = []
            for name in self._runtime.list_skills():
                try:
                    skill = self._runtime.get_skill(name).unwrap()
                    infos.append(SkillInfo(name=name, description=skill.description))
                except Exception as e:
                    logger.warning(f"Could not load skill '{name}' for popup: {e}")
                    infos.append(SkillInfo(name=name, missing=True))
            result = await self._app.select_skills(
                skills=infos,
                persona_name=persona.name,
                persona_available_skills=effective_available_skills(
                    None, persona
                ),
                conversation_available_skills=conversation.available_skills,
                active_skills=effective_active_skills(conversation, persona),
            )
            if isinstance(result, Failure):
                return
            new_config = result.unwrap()
            if new_config is None:
                return
            async with self._app.agent_loop.pause():
                conversation.available_skills = new_config.available_skills
                conversation.active_skills = list(new_config.active_skills)
                # Defense in depth: enforce active ⊆ effective available
                effective = effective_available_skills(conversation, persona)
                removed = prune_active_skills(conversation, effective)
            if new_config.available_skills is None:
                avail_str = f"inherit persona '{persona.name}'"
            else:
                avail_str = ", ".join(new_config.available_skills) or "none"
            active_str = ", ".join(conversation.active_skills or []) or "none"
            message = f"Skills updated — available: {avail_str}; active: {active_str}"
            if removed:
                message += f" (removed inactive-from-available: {', '.join(removed)})"
            self._notify(message)

    # Helper methods

    def _notify(self, text: str, severity: SeverityLevel = "information"):
        # markup=False: messages (esp. error texts) may contain square
        # brackets (e.g. "[Errno 2] ..."), which would otherwise be parsed
        # as markup and raise MarkupError while rendering the toast,
        # crashing the whole app.
        self._app.notify(text, markup=False, severity=severity)

    def _handle_shell_command(
        self, cmd: str, stdin=None, stdout=None, stderr=None
    ) -> None:
        args = shlex.split(cmd)
        if len(args) == 0:
            self._notify("No command specified")
            return
        if args[0] == "cd":
            if len(args) != 2:
                self._notify("usage: cd PATH")
                return
            try:
                os.chdir(args[1])
            except Exception as e:
                self._notify(f"{e}")
            self._notify(f"cwd: {os.getcwd()}")
        else:
            process = subprocess.run(
                cmd,
                text=True,
                shell=True,
                check=True,
                stderr=stderr,
                stdout=stdout,
                stdin=stdin,
            )
            # TODO: Maybe introduce a new popup that can show a longer message
            # and only show one-liners as notification
            self._notify(process.stdout)

    def _list_conversations(self, base_path: Path) -> list[str]:
        if not base_path.exists():
            return []
        files = [
            (path.stat().st_mtime, path.name[:-14])
            for path in base_path.iterdir()
            if path.is_file() and path.name.endswith("_metadata.json")
        ]
        files.sort(key=lambda item: item[0], reverse=True)
        return [name for _, name in files]

    async def handle(self, cmd: str) -> bool:
        if self._app.action_lock.locked():
            return False
        async with self._app.action_lock:
            try:
                if cmd.strip().startswith(":"):
                    cmd_raw = cmd[1:]
                    await asyncio.get_event_loop().run_in_executor(
                        None, self._handle_shell_command, cmd_raw, None, subprocess.PIPE
                    )

                    return True
                else:
                    args = self._parser.parse_args(shlex.split(cmd))
                    return await args.callback(args)
            except SystemExit:
                # argparse still uses SystemExit for help. Never let it terminate
                # the Textual app; parsing errors themselves raise ValueError above.
                pass
            except Exception as e:
                logger.error(f"error while executing command '{cmd}' ({type(e)}): {e}")
                self._notify(
                    f"error while executing command '{cmd}' ({type(e)}): {e}",
                    severity="error",
                )
        return True

    def _build_parser(self, subparsers: _SubParsersAction):
        quit_parser = subparsers.add_parser(
            "quit", help="Quit", aliases=["q"], exit_on_error=False
        )
        quit_parser.add_argument(
            "--force", "-f", action="store_true", help="Force quit the app"
        )
        quit_parser.set_defaults(callback=self.quit)

        save_parser = subparsers.add_parser(
            "save", help="Save the conversation", exit_on_error=False
        )
        save_parser.set_defaults(callback=self.save)
        save_parser.add_argument(
            "name",
            nargs="?",
            type=str,
            help="The name of the conversation",
        )

        load_parser = subparsers.add_parser(
            "load", help="Load the conversation", exit_on_error=False
        )
        load_parser.set_defaults(callback=self.load)
        load_parser.add_argument(
            "name",
            nargs="?",
            type=str,
            help="Name of the conversation to load",
        )

        lsave_parser = subparsers.add_parser(
            "lsave",
            help="Save the conversation into the local .bond directory",
            aliases=["local-save"],
            exit_on_error=False,
        )
        lsave_parser.set_defaults(callback=self.lsave)
        lsave_parser.add_argument(
            "name",
            nargs="?",
            type=str,
            help="The name of the conversation",
        )

        lload_parser = subparsers.add_parser(
            "lload",
            help="Load a conversation from the local .bond directory",
            aliases=["local-load"],
            exit_on_error=False,
        )
        lload_parser.set_defaults(callback=self.lload)
        lload_parser.add_argument(
            "name",
            nargs="?",
            type=str,
            help="Name of the conversation to load",
        )

        new_parser = subparsers.add_parser(
            "new", help="Create a new conversation", exit_on_error=False
        )
        new_parser.add_argument(
            "--to", type=str, help="Persona for the new conversation"
        )
        new_parser.set_defaults(callback=self.new)

        forget_parser = subparsers.add_parser(
            "forget", help="Quit without saving", exit_on_error=False
        )
        forget_parser.add_argument(
            "--force", "-f", action="store_true", help="Force quit the app"
        )
        forget_parser.set_defaults(callback=self.forget)

        remember_parser = subparsers.add_parser(
            "remember", help="Save and quit", exit_on_error=False
        )
        remember_parser.add_argument(
            "--force", "-f", action="store_true", help="Force quit the app"
        )
        remember_parser.set_defaults(callback=self.remember)

        to_parser = subparsers.add_parser(
            "talk-to",
            help="Set which persona will answer your requests",
            aliases=["ask", "to", "talk-with", "talk"],
            exit_on_error=False,
        )
        to_parser.set_defaults(callback=self.to)
        to_parser.add_argument("name", type=str, help="Name of the persona")

        del_parser = subparsers.add_parser(
            "delete",
            help="Delete the last n messages",
            aliases=["del"],
            exit_on_error=False,
        )
        del_parser.set_defaults(callback=self.delete)
        del_parser.add_argument(
            "n", nargs="?", type=int, default=1, help="Number of turns to delete"
        )

        summarize_parser = subparsers.add_parser(
            "summarize",
            help="Create a summary of the conversation",
            aliases=["sum"],
            exit_on_error=False,
        )
        summarize_parser.set_defaults(callback=self.summarize)

        name_parser = subparsers.add_parser(
            "get_name",
            help="Show the name of the conversation",
            aliases=["name"],
            exit_on_error=False,
        )
        name_parser.set_defaults(callback=self.get_name)

        detach_parser = subparsers.add_parser(
            "detach",
            help="detach from the named conversation (will not be saved anymore)",
            exit_on_error=False,
        )
        detach_parser.set_defaults(callback=self.detach)

        skills_parser = subparsers.add_parser(
            "skills",
            help="Manage available and active skills for this conversation",
            aliases=["skill"],
            exit_on_error=False,
        )
        skills_parser.set_defaults(callback=self.skills)
