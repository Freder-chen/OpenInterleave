"""Scrollable conversation with a separate, always editable prompt."""

from contextlib import aclosing, suppress

from prompt_toolkit import Application
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Dimension, HSplit, Layout, UIContent, UIControl, Window
from prompt_toolkit.mouse_events import MouseEventType
from prompt_toolkit.widgets import Label, TextArea
from wcwidth import wrap

from openinterleave import ContextError, Environment, Event, Runtime

from ..cli import event_label, tool_call_labels

MUTED = "fg:ansibrightblack"
ACCENT = "bold fg:ansicyan"


def safe_text(text):
    # Escape terminal control sequences in model output, file names and diffs.
    return "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1] for c in text)


def _rows(messages, width):
    return [
        (style, row)
        for style, text in messages
        for line in safe_text(text).split("\n")
        for row in wrap(line, width, drop_whitespace=False) or [""]
    ]


class Transcript(UIControl):
    def __init__(self):
        self.messages = [(MUTED, "Edits and shell commands run without confirmation.")]
        self.reply = []
        self.width = 0
        self.rows = []
        self.top = None  # Follow new output until the user scrolls up.
        self.bottom = self.height = 0

    def append(self, style, text):
        # Commit the streamed reply before displaying the next event.
        self.reply.append((style, text))
        self.messages.extend(self.reply)
        if self.width:
            self.rows.extend(_rows(self.reply, self.width))
        self.reply.clear()

    def event(self, event):
        if event.interrupted:
            self.append("bold fg:ansiyellow", f"Interrupt · {event_label(event)}")
        if event.role == "observation":
            self.append(MUTED, event.text)
        elif event.role == "tool" and event.status != "running":
            status = event.status
            detail = event.text if status != "ok" or event.name == "apply_patch" else ""
            if status == "ok" and event.name == "shell" and event.text.startswith("Exit code "):
                code, _, output = event.text.removeprefix("Exit code ").partition("\n")
                status = f"exit {code}"
                if code != "0":
                    detail = output.rstrip().rpartition("\n")[2]
            label = f"Tool Response · {event_label(event)} ({status})"
            if detail := " ".join(detail.split()):
                label += " · " + (detail if len(detail) <= 80 else detail[:79] + "…")
            self.append(MUTED if status in ("ok", "exit 0") else "fg:ansired", label)

    def preview(self, thought, answer):
        self.reply.clear()
        if thought:
            self.reply.append((MUTED, f"Thinking · {thought}"))
        if answer:
            self.reply.extend([(ACCENT, "Assistant"), ("", answer)])

    def create_content(self, width, height):
        if self.width != width:
            self.width = width
            self.rows = _rows(self.messages, width)
        history = len(self.rows)
        reply = _rows(self.reply, width)
        self.height = height
        self.bottom = max(0, history + len(reply) - height)
        top = self.bottom if self.top is None else min(self.top, self.bottom)
        end = top + height
        visible = self.rows[top:end]
        if end > history:
            visible.extend(reply[max(0, top - history) : end - history])
        return UIContent(
            get_line=lambda i: [visible[i]], line_count=len(visible), show_cursor=False
        )

    def scroll(self, delta):
        top = self.bottom if self.top is None else self.top
        self.top = max(0, top + delta) if top + delta < self.bottom else None

    def mouse_handler(self, mouse_event):
        if mouse_event.event_type == MouseEventType.SCROLL_UP:
            self.scroll(-3)
        elif mouse_event.event_type == MouseEventType.SCROLL_DOWN:
            self.scroll(3)
        else:
            return NotImplemented


async def interact(workspace, backend, protocol, tools):
    env = None
    chat = Transcript()
    prompt = TextArea(
        prompt=[(ACCENT, "› ")], height=Dimension(min=1, max=4), dont_extend_height=True
    )
    bindings = KeyBindings()

    @bindings.add("enter")
    def submit(event):
        text = prompt.text.strip()
        if text == "/exit":
            event.app.exit()
            return
        if text:
            if env is None or env.close_reason is not None:
                return
            env.emit(Event("user", text))
            chat.append(ACCENT, f"\n› {text}")
            chat.top = None
        prompt.buffer.reset(append_to_history=True)

    @bindings.add("c-c")
    @bindings.add("c-d", filter=Condition(lambda: not prompt.text))
    def quit_app(event):
        event.app.exit()

    @bindings.add("pageup")
    @bindings.add("pagedown")
    def page(event):
        step = max(1, chat.height - 1)
        chat.scroll(-step if event.key_sequence[0].key == "pageup" else step)

    title = Label(
        [(ACCENT, "OpenInterleave"), ("", f" · {safe_text(str(workspace.root))}")], wrap_lines=False
    )
    layout = HSplit(
        [
            title,
            Window(chat),
            Window(height=1, char="─", style=MUTED),
            prompt,
            Label("Enter send   PgUp/PgDn scroll   /exit", style=MUTED, wrap_lines=False),
        ]
    )
    app = Application(
        layout=Layout(layout, focused_element=prompt),
        key_bindings=bindings,
        full_screen=True,
        mouse_support=True,
        erase_when_done=True,
    )

    async def consume():
        nonlocal env
        while not app.is_done:
            env = Environment(
                tools, interactive=True, compact_after_tokens=int(0.7 * backend.max_model_len)
            )
            runtime = Runtime(backend, protocol, env)
            shown_calls = 0
            try:
                env.watch("workspace", workspace.changes())
                async with aclosing(runtime.stream()) as stream:
                    async for item in stream:
                        if isinstance(item, Event):
                            chat.event(item)
                        elif runtime.session.call_count > shown_calls:
                            for label in tool_call_labels(runtime.session, shown_calls):
                                with suppress(Exception):
                                    chat.append("fg:ansicyan", f"Tool Call · {label}")
                            shown_calls = runtime.session.call_count
                        elif runtime.reply_text:
                            chat.preview(*protocol.preview(runtime.reply_text))
                        app.invalidate()
            except ContextError as error:
                message = str(error)
            except Exception as error:
                app.exit(exception=error)
                return
            else:
                if runtime.finish_reason != "length":
                    app.exit(result=runtime.finish_reason)
                    return
                message = "Generation reached the token limit"
            chat.append("fg:ansired", f"{message}. Send a new request to start over.")
            chat.top = None
            app.invalidate()

    def start():
        # Register after the application resets its tasks so exit joins the stream.
        app.create_background_task(consume())

    return await app.run_async(pre_run=start, set_exception_handler=False)
