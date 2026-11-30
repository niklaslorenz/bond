from returns.result import Failure

from bond.fs_access import AccessMode
from bond.tools import tool


@tool.tool(
    name="remove_file",
    description="""
    Remove (delete) a single file at the specified path.
    This might prompt a confirmation request to the user.
    When removing files outside of the current working directory, the user has to manually grant access.
    Only files can be removed — directories are refused.
    A symbolic link is removed as a link; its target is never touched.
    `.bond` and `.git` directories are read-only: removing files inside them is not allowed.
    """,
    parameters={
        "file_path": tool.FunctionParameter(
            type="string", description="The path of the file to remove"
        ),
    },
    required=["file_path"],
)
def remove_file(context: tool.ToolCallContext, file_path: str) -> str:
    grant = context.request_fs_access(
        file_path,
        AccessMode.WRITE,
        purpose=f"Bond wants to remove the file {file_path}.",
    )
    if isinstance(grant, Failure):
        return grant.failure()
    authorized = grant.unwrap()
    path = authorized.path
    if not authorized.exists() and not authorized.is_symlink():
        return "error: file does not exist"
    if authorized.is_dir():
        return "error: path is a directory, only files can be removed"

    unlink_res = authorized.unlink()
    if isinstance(unlink_res, Failure):
        return unlink_res.failure()
    return f"Removed file {path}"
