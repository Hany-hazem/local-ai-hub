"""The Engine tab's terminals: a program on a pseudo-terminal, joined to one WebSocket.

Browser -> hub: bytes are keys, text is {"cols", "rows"}. Hub -> browser: bytes for the screen. The program ends with its connection."""
import asyncio, contextlib, fcntl, json, os, pty, signal, struct, termios
from pathlib import Path

from starlette.websockets import WebSocket, WebSocketDisconnect

MAX_OPEN = 8
running: set[int] = set()   # pids


def command(kind: str, strata_dir: str, strata_url: str) -> list[str] | None:
    return {"monitor": [".venv/bin/python", "strata.py", "monitor", "--url", strata_url],
            "shell": ["bash", "--rcfile", str(Path(__file__).with_name("term.bashrc")), "-i"]}.get(kind)


def resize(fd: int, size: dict) -> None:
    cols, rows = (max(2, min(500, int(size[k]))) for k in ("cols", "rows"))
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


async def ready(fd: int, write: bool = False) -> None:
    loop, fut = asyncio.get_running_loop(), asyncio.get_running_loop().create_future()
    add, remove = (loop.add_writer, loop.remove_writer) if write else (loop.add_reader, loop.remove_reader)
    add(fd, lambda: fut.done() or fut.set_result(None))
    try:
        await fut
    finally:
        remove(fd)


async def screen(ws: WebSocket, fd: int) -> None:
    """Program -> browser. Reads only as fast as the browser takes it, so a flood of output waits in the program."""
    while True:
        await ready(fd)
        try:
            data = os.read(fd, 65536)
        except BlockingIOError:
            continue
        except OSError:  # EIO: the program closed its side
            return
        if not data:
            return
        await ws.send_bytes(data)


async def keys(ws: WebSocket, fd: int) -> None:
    while (msg := await ws.receive())["type"] != "websocket.disconnect":
        if msg.get("text"):
            with contextlib.suppress(ValueError, KeyError, TypeError):
                resize(fd, json.loads(msg["text"]))
            continue
        data = msg.get("bytes") or b""
        while data:
            try:
                data = data[os.write(fd, data):]
            except BlockingIOError:
                await ready(fd, write=True)


async def serve(ws: WebSocket, cmd: list[str], cwd: str, env: dict) -> None:
    await ws.accept()
    if len(running) >= MAX_OPEN:
        return await ws.close(1013, f"{MAX_OPEN} terminals are open already")
    master, slave = pty.openpty()
    with contextlib.suppress(ValueError, KeyError, TypeError):
        resize(master, ws.query_params)
    try:
        # setsid --ctty: a session of its own with this terminal, so Ctrl+C and job control work
        proc = await asyncio.create_subprocess_exec("setsid", "--ctty", *cmd, cwd=cwd, env=env, stdin=slave, stdout=slave, stderr=slave)
    except OSError as e:
        os.close(master)
        return await ws.close(1011, str(e)[:100])
    finally:
        os.close(slave)
    os.set_blocking(master, False)
    running.add(proc.pid)
    tasks = [asyncio.create_task(screen(ws, master)), asyncio.create_task(keys(ws, master))]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        os.close(master)  # hangs up: the shell and what it runs in front get SIGHUP
        try:
            await asyncio.wait_for(proc.wait(), 3)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
        running.discard(proc.pid)
        with contextlib.suppress(RuntimeError, WebSocketDisconnect):  # already closed by the browser
            await ws.close(1000, f"ended with code {proc.returncode}")
