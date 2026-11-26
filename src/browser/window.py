"""Windows-only control for the visible browser and its OS-level UI.

Playwright MCP can navigate and click inside a page, but it cannot open a real
browser window, press browser chrome shortcuts, or close other windows. This
module finds Chromium-based browser windows (Playwright, Chrome, Edge, or
DuckDuckGo Browser) and drives them with standard Win32 calls. It is a no-op
with a clear message on other platforms.
"""

from __future__ import annotations

import os
import subprocess
import time
from typing import Any, ClassVar, NamedTuple

from .config import external_browser_enabled

if os.name == "nt":  # pragma: no cover - exercised on Windows only
    import ctypes
    from ctypes import wintypes
else:  # pragma: no cover - non-Windows hosts still import the module
    ctypes = None  # type: ignore[assignment]
    wintypes = None  # type: ignore[assignment]

SW_MINIMIZE = 6
SW_MAXIMIZE = 3
SW_RESTORE = 9

GW_OWNER = 4
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
WM_CLOSE = 0x0010
CF_UNICODETEXT = 13

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
INPUT_KEYBOARD = 1
VK_MENU = 0x12

DEFAULT_PLAYWRIGHT_PROCESS_HINTS = ("ms-playwright",)
DEFAULT_EXTERNAL_BROWSER_PROCESS_HINTS = (
    "duckduckgo",
    "chrome.exe",
    "msedge.exe",
    "chromium",
    "brave.exe",
    "vivaldi.exe",
    "opera.exe",
)

_VIRTUAL_KEYS = {
    "shift": 0x10,
    "control": 0x11,
    "ctrl": 0x11,
    "alt": 0x12,
    "enter": 0x0D,
    "return": 0x0D,
    "escape": 0x1B,
    "tab": 0x09,
    "space": 0x20,
    "comma": 0xBC,
    "period": 0xBE,
    "minus": 0xBD,
    "equal": 0xBB,
    "plus": 0xBB,
    "0": 0x30,
    "d": 0x44,
    "h": 0x48,
    "j": 0x4A,
    "l": 0x4C,
    "n": 0x4E,
    "o": 0x4F,
    "p": 0x50,
    "t": 0x54,
    "v": 0x56,
    "w": 0x57,
    "c": 0x43,
}

_KEY_ALIASES = {
    "cmd": "control",
    "command": "control",
    "ctrl": "control",
    "plus": "equal",
    "+": "equal",
}

_SHOW_ACTIONS = {
    "minimize": SW_MINIMIZE,
    "minimise": SW_MINIMIZE,
    "maximize": SW_MAXIMIZE,
    "maximise": SW_MAXIMIZE,
    "fullscreen": SW_MAXIMIZE,
    "restore": SW_RESTORE,
    "unmaximize": SW_RESTORE,
    "normal": SW_RESTORE,
    "show": SW_RESTORE,
    "focus": SW_RESTORE,
}

_FOCUS_ACTIONS = frozenset({"focus", "restore", "maximize", "fullscreen", "show"})

_ZOOM_SHORTCUTS = {
    "in": "Control+Equal",
    "zoom_in": "Control+Equal",
    "out": "Control+Minus",
    "zoom_out": "Control+Minus",
    "reset": "Control+0",
    "normal": "Control+0",
    "100": "Control+0",
}

_UI_SHORTCUTS = {
    "settings": "Control+Comma",
    "add_bookmark": "Control+D",
    "bookmark": "Control+D",
    "show_bookmarks": "Control+Shift+O",
    "bookmarks": "Control+Shift+O",
    "downloads": "Control+J",
    "history": "Control+H",
}

# The blue Print button lives in Chromium's browser UI, not in the page DOM.
# Windows UI Automation is the reliable way to invoke that exact button.
_PRINT_BUTTON_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient
$hwnd = [int]$env:JARVIS_BROWSER_HWND
$root = [System.Windows.Automation.AutomationElement]::RootElement
$windowCondition = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::NativeWindowHandleProperty,
    $hwnd
)
$window = $root.FindFirst([System.Windows.Automation.TreeScope]::Children, $windowCondition)
if ($null -eq $window) { Write-Output 'NO_WINDOW'; exit 1 }
$buttonCondition = New-Object System.Windows.Automation.AndCondition(
    (New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Button
    )),
    (New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::NameProperty,
        'Print'
    ))
)
$deadline = [DateTime]::UtcNow.AddSeconds(6)
$button = $null
do {
    $button = $window.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $buttonCondition)
    if ($null -ne $button) { break }
    Start-Sleep -Milliseconds 200
} while ([DateTime]::UtcNow -lt $deadline)
if ($null -eq $button) { Write-Output 'NO_BUTTON'; exit 2 }
$invoke = $button.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern)
$invoke.Invoke()
Write-Output 'PRINT_PRESSED'
"""


class BrowserWindow(NamedTuple):
    """A visible top-level Chromium-based browser window."""

    hwnd: int
    title: str
    process_path: str
    pid: int = 0


if os.name == "nt":  # pragma: no cover - Windows-only ctypes structures

    class MOUSEINPUT(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class INPUTUNION(ctypes.Union):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("mi", MOUSEINPUT),
            ("ki", KEYBDINPUT),
            ("hi", HARDWAREINPUT),
        ]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("type", wintypes.DWORD),
            ("u", INPUTUNION),
        ]


def _action_to_show_command(action: str) -> int:
    """Translate a spoken window action into a Win32 ShowWindow command."""
    key = action.strip().casefold().replace("-", "_").replace(" ", "_")
    try:
        return _SHOW_ACTIONS[key]
    except KeyError as exc:
        allowed = ", ".join(sorted(set(_SHOW_ACTIONS)))
        raise ValueError(
            f"Unsupported window action {action!r}. Use one of: {allowed}."
        ) from exc


def _is_focus_action(action: str) -> bool:
    key = action.strip().casefold().replace("-", "_").replace(" ", "_")
    return key in _FOCUS_ACTIONS


def _process_hints() -> tuple[str, ...]:
    raw = os.getenv("JARVIS_BROWSER_PROCESS_HINTS", "").strip()
    if raw:
        hints = tuple(part.strip().lower() for part in raw.split(",") if part.strip())
        if hints:
            return hints
    if external_browser_enabled():
        return DEFAULT_EXTERNAL_BROWSER_PROCESS_HINTS
    # Without CDP we own only the Playwright-launched window. Never let a
    # "close other windows" command sweep up the user's personal Chrome windows.
    return DEFAULT_PLAYWRIGHT_PROCESS_HINTS


def _process_path(pid: int, kernel32: Any) -> str:
    """Return the executable path for a PID without needing psutil."""
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buffer = ctypes.create_unicode_buffer(4096)
        size = wintypes.DWORD(len(buffer))
        if not kernel32.QueryFullProcessImageNameW(
            handle, 0, buffer, ctypes.byref(size)
        ):
            return ""
        return buffer.value
    finally:
        kernel32.CloseHandle(handle)


def _find_browser_windows(
    user32: Any, kernel32: Any, wnd_enum_proc: Any
) -> list[BrowserWindow]:
    """Return every visible Chromium-based browser window we can control."""
    matches: list[BrowserWindow] = []
    hints = _process_hints()

    @wnd_enum_proc
    def enum_windows(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.GetWindow(hwnd, GW_OWNER):
            return True

        class_buffer = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, class_buffer, len(class_buffer))
        if "Chrome_WidgetWin" not in class_buffer.value:
            return True

        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        process_path = _process_path(pid.value, kernel32)
        normalized_path = process_path.replace("\\", "/").casefold()
        if not any(hint in normalized_path for hint in hints):
            return True

        title_length = user32.GetWindowTextLengthW(hwnd)
        title_buffer = ctypes.create_unicode_buffer(title_length + 1)
        user32.GetWindowTextW(hwnd, title_buffer, len(title_buffer))
        matches.append(
            BrowserWindow(int(hwnd), title_buffer.value, process_path, int(pid.value))
        )
        return True

    user32.EnumWindows(enum_windows, 0)
    return matches


def _find_browser_window(
    user32: Any, kernel32: Any, wnd_enum_proc: Any
) -> BrowserWindow | None:
    windows = _find_browser_windows(user32, kernel32, wnd_enum_proc)
    return windows[0] if windows else None


def _configure_api() -> tuple[Any, Any, Any]:
    """Configure ctypes signatures once for the current process."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    wnd_enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    user32.EnumWindows.argtypes = [wnd_enum_proc, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetWindow.restype = wintypes.HWND
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.SwitchToThisWindow.argtypes = [wintypes.HWND, wintypes.BOOL]
    user32.SwitchToThisWindow.restype = None
    user32.PostMessageW.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    user32.PostMessageW.restype = wintypes.BOOL
    user32.keybd_event.argtypes = [
        wintypes.BYTE,
        wintypes.BYTE,
        wintypes.DWORD,
        ctypes.c_size_t,
    ]
    user32.keybd_event.restype = None
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT

    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    return user32, kernel32, wnd_enum_proc


def list_browser_windows() -> list[BrowserWindow]:
    """List visible browser windows on Windows."""
    if os.name != "nt" or ctypes is None:
        return []
    user32, kernel32, wnd_enum_proc = _configure_api()
    return _find_browser_windows(user32, kernel32, wnd_enum_proc)


def focus_browser_window(hwnd: int | None = None) -> BrowserWindow:
    """Bring a browser window to the foreground and return it."""
    windows = list_browser_windows()
    if not windows:
        raise RuntimeError("No visible browser window is open.")
    window = (
        next((item for item in windows if item.hwnd == hwnd), None) if hwnd else None
    )
    if window is None:
        window = windows[0]

    user32, _kernel32, _wnd_enum_proc = _configure_api()
    if user32.IsIconic(window.hwnd):
        user32.ShowWindow(window.hwnd, SW_RESTORE)
    user32.SwitchToThisWindow(window.hwnd, True)
    # Windows only allows a background process to steal focus after a user input
    # event. A synthetic Alt press satisfies that rule without changing the page.
    user32.keybd_event(VK_MENU, 0, 0, 0)
    user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
    user32.SetForegroundWindow(window.hwnd)
    time.sleep(0.08)
    return window


def browser_window_is_foreground(hwnd: int | None = None) -> bool:
    """Return whether one of our browser windows already has keyboard focus."""
    if os.name != "nt" or ctypes is None:
        return False
    user32, _kernel32, _wnd_enum_proc = _configure_api()
    foreground = int(user32.GetForegroundWindow())
    if hwnd is not None:
        return foreground == hwnd
    return any(foreground == window.hwnd for window in list_browser_windows())


def _browser_window_for_input(hwnd: int | None = None) -> BrowserWindow:
    """Focus only when needed, preserving a field the user already focused."""
    windows = list_browser_windows()
    if hwnd is not None:
        current = next((window for window in windows if window.hwnd == hwnd), None)
    else:
        current = next(
            (window for window in windows if browser_window_is_foreground(window.hwnd)),
            None,
        )
    return current or focus_browser_window(hwnd)


def close_browser_windows(*, except_hwnd: int | None = None) -> int:
    """Close every controlled browser window except the optional new window."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    closed = 0
    for window in list_browser_windows():
        if window.hwnd == except_hwnd:
            continue
        user32.PostMessageW(window.hwnd, WM_CLOSE, 0, 0)
        closed += 1
    if closed:
        time.sleep(0.2)
    return closed


def _send_key(user32: Any, code: int, *, up: bool = False) -> None:
    flags = KEYEVENTF_KEYUP if up else 0
    user32.keybd_event(code, 0, flags, 0)
    time.sleep(0.015)


def send_browser_shortcut(
    combo: str, *, hwnd: int | None = None, focus: bool = True
) -> str:
    """Press a browser shortcut such as Control+Shift+N on the real window."""
    if os.name != "nt" or ctypes is None:
        raise RuntimeError("Browser shortcuts are only available on Windows.")

    parts = [part.strip().casefold() for part in combo.split("+") if part.strip()]
    if not parts:
        raise ValueError("A browser shortcut is required.")
    if focus:
        focus_browser_window(hwnd)
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    modifiers = [_KEY_ALIASES.get(part, part) for part in parts[:-1]]
    key = _KEY_ALIASES.get(parts[-1], parts[-1])
    try:
        modifier_codes = [_VIRTUAL_KEYS[name] for name in modifiers]
        key_code = _VIRTUAL_KEYS[key]
    except KeyError as exc:
        raise ValueError(f"Unsupported browser shortcut {combo!r}.") from exc

    for code in modifier_codes:
        _send_key(user32, code)
    _send_key(user32, key_code)
    _send_key(user32, key_code, up=True)
    for code in reversed(modifier_codes):
        _send_key(user32, code, up=True)
    return combo


def type_browser_text(text: str) -> None:
    """Type Unicode text into the focused browser field."""
    if os.name != "nt" or ctypes is None:
        raise RuntimeError("Typing into the browser is only available on Windows.")
    user32, _kernel32, _wnd_enum_proc = _configure_api()
    utf16 = text.encode("utf-16-le")
    for offset in range(0, len(utf16), 2):
        code_unit = int.from_bytes(utf16[offset : offset + 2], "little")
        inputs = (INPUT * 2)(
            INPUT(
                type=INPUT_KEYBOARD,
                u=INPUTUNION(ki=KEYBDINPUT(0, code_unit, KEYEVENTF_UNICODE, 0, 0)),
            ),
            INPUT(
                type=INPUT_KEYBOARD,
                u=INPUTUNION(
                    ki=KEYBDINPUT(
                        0, code_unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, 0
                    )
                ),
            ),
        )
        sent = user32.SendInput(2, inputs, ctypes.sizeof(INPUT))
        if sent != 2:
            raise RuntimeError("Windows did not accept the browser text input.")


def navigate_browser_window(url: str, hwnd: int | None = None) -> None:
    """Type a URL into the focused browser window's address bar."""
    window = focus_browser_window(hwnd)
    send_browser_shortcut("Control+L", hwnd=window.hwnd)
    time.sleep(0.05)
    type_browser_text(url)
    send_browser_shortcut("Enter", hwnd=window.hwnd)


def _wait_for_new_window(
    before: set[int], *, timeout: float = 2.0
) -> BrowserWindow | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for window in list_browser_windows():
            if window.hwnd not in before:
                return window
        time.sleep(0.08)
    return None


def open_new_browser_window(
    url: str | None = None, *, close_existing: bool = False
) -> str:
    """Open a real browser window, optionally closing the other browser windows."""
    before_windows = list_browser_windows()
    if not before_windows:
        raise RuntimeError("Open a page first so Jarvis has a browser window to use.")
    before = {window.hwnd for window in before_windows}
    focus_browser_window(before_windows[0].hwnd)
    send_browser_shortcut("Control+N", hwnd=before_windows[0].hwnd)

    created = _wait_for_new_window(before)
    if created is None:
        raise RuntimeError("The browser did not open a new window.")

    if url:
        navigate_browser_window(url, hwnd=created.hwnd)
    closed = 0
    if close_existing:
        closed = close_browser_windows(except_hwnd=created.hwnd)
    suffix = f" Closed {closed} other window(s)." if close_existing else ""
    return "Opened a new browser window." + suffix


def open_incognito_window(url: str | None = None) -> str:
    """Open the browser's native private/incognito window."""
    windows = list_browser_windows()
    if not windows:
        raise RuntimeError("Open a page first so Jarvis has a browser window to use.")
    before = {window.hwnd for window in windows}
    focus_browser_window(windows[0].hwnd)
    send_browser_shortcut("Control+Shift+N", hwnd=windows[0].hwnd)

    created = _wait_for_new_window(before)
    if created is None:
        raise RuntimeError("The browser did not open an incognito window.")
    if url:
        navigate_browser_window(url, hwnd=created.hwnd)
    return "Opened an incognito browser window."


def zoom_browser(direction: str) -> str:
    """Zoom the visible browser in, out, or back to 100%."""
    key = direction.strip().casefold().replace("-", "_").replace(" ", "_")
    try:
        combo = _ZOOM_SHORTCUTS[key]
    except KeyError as exc:
        allowed = ", ".join(sorted({"in", "out", "reset"}))
        raise ValueError(
            f"Unsupported zoom direction {direction!r}. Use {allowed}."
        ) from exc
    send_browser_shortcut(combo)
    return f"Browser zoom {key} completed."


def browser_ui_action(action: str) -> str:
    """Open browser settings, bookmarks, downloads, history, or bookmark a page."""
    key = action.strip().casefold().replace("-", "_").replace(" ", "_")
    try:
        combo = _UI_SHORTCUTS[key]
    except KeyError as exc:
        allowed = ", ".join(sorted(_UI_SHORTCUTS))
        raise ValueError(
            f"Unsupported browser UI action {action!r}. Use one of: {allowed}."
        ) from exc

    window = focus_browser_window()
    send_browser_shortcut(combo, hwnd=window.hwnd)
    if action in {"add_bookmark", "bookmark"}:
        # Chromium focuses the Save button in the bookmark bubble after Ctrl+D.
        time.sleep(0.25)
        send_browser_shortcut("Enter", hwnd=window.hwnd)
    if action == "settings":
        # Some Chromium builds ignore Ctrl+, in automation-launched windows.
        time.sleep(0.4)
        titles = " ".join(item.title.casefold() for item in list_browser_windows())
        if "settings" not in titles:
            navigate_browser_window("chrome://settings", hwnd=window.hwnd)
    return f"Browser action '{action}' completed."


def read_browser_clipboard() -> str:
    """Read Unicode text from the Windows clipboard."""
    if os.name != "nt" or ctypes is None:
        raise RuntimeError("Clipboard access is only available on Windows.")

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL

    if not user32.OpenClipboard(None):
        raise RuntimeError("Windows did not allow Jarvis to read the clipboard.")
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            raise RuntimeError("Windows did not unlock the clipboard text.")
        try:
            return ctypes.wstring_at(pointer)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def open_browser_print_dialog() -> str:
    """Open Chromium's real print dialog with Control+P."""
    window = focus_browser_window()
    send_browser_shortcut("Control+P", hwnd=window.hwnd)
    return "Browser print dialog opened."


def _invoke_print_button(window: BrowserWindow) -> None:
    """Invoke Chromium's actual Print button through Windows UI Automation."""
    if os.name != "nt":
        raise RuntimeError("Pressing the print button is only available on Windows.")

    env = dict(os.environ)
    env["JARVIS_BROWSER_HWND"] = str(window.hwnd)
    try:
        completed = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                _PRINT_BUTTON_SCRIPT,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=12,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"Windows UI Automation could not press Print: {exc}"
        ) from exc

    output = (completed.stdout or "").strip()
    if "PRINT_PRESSED" in output:
        return
    if "NO_WINDOW" in output:
        raise RuntimeError("The browser window is no longer available for printing.")
    if "NO_BUTTON" in output:
        raise RuntimeError(
            "The blue Print button was not found. Open the print dialog again and "
            "try once more."
        )
    detail = output or (completed.stderr or "").strip() or "no output"
    raise RuntimeError(f"Windows UI Automation did not press Print: {detail}")


def press_browser_print_button() -> str:
    """Invoke the blue Print button in Chromium's print dialog."""
    window = _browser_window_for_input()
    _invoke_print_button(window)
    return "Browser Print button pressed."


def write_browser_clipboard(text: str) -> str:
    """Put exact text on the Windows clipboard."""
    if os.name != "nt" or ctypes is None:
        raise RuntimeError("Clipboard access is only available on Windows.")

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL

    buffer = ctypes.create_unicode_buffer(text)
    size = ctypes.sizeof(buffer)
    handle = kernel32.GlobalAlloc(0x0002, size)  # GMEM_MOVEABLE
    if not handle:
        raise RuntimeError("Windows could not allocate clipboard memory.")
    pointer = kernel32.GlobalLock(handle)
    if not pointer:
        raise RuntimeError("Windows could not lock clipboard memory.")
    try:
        ctypes.memmove(pointer, buffer, size)
    finally:
        kernel32.GlobalUnlock(handle)

    if not user32.OpenClipboard(None):
        raise RuntimeError("Windows did not allow Jarvis to write the clipboard.")
    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(CF_UNICODETEXT, handle):
            raise RuntimeError("Windows rejected the clipboard text.")
        handle = None  # SetClipboardData takes ownership of the global memory.
    finally:
        user32.CloseClipboard()
        if handle:
            kernel32.GlobalFree(handle)
    return text


def copy_browser_selection(text: str | None = None) -> str:
    """Copy exact text, or the current page selection, to the clipboard."""
    if text is not None:
        return write_browser_clipboard(text)
    window = _browser_window_for_input()
    send_browser_shortcut("Control+C", hwnd=window.hwnd, focus=False)
    time.sleep(0.05)
    return read_browser_clipboard()


def paste_browser_clipboard() -> str:
    """Paste the clipboard into the currently focused browser field."""
    window = _browser_window_for_input()
    send_browser_shortcut("Control+V", hwnd=window.hwnd, focus=False)
    return "Clipboard pasted into the focused browser field."


def control_browser_window(action: str) -> str:
    """Minimize, maximize, restore, or focus Jarvis's visible browser window."""
    command = _action_to_show_command(action)
    if os.name != "nt" or ctypes is None:
        return "Window control is only available on Windows."

    user32, kernel32, wnd_enum_proc = _configure_api()
    window = _find_browser_window(user32, kernel32, wnd_enum_proc)
    if window is None:
        return "No visible browser window is open."

    user32.ShowWindow(window.hwnd, command)
    if _is_focus_action(action):
        user32.SetForegroundWindow(window.hwnd)

    title = window.title or "the browser window"
    return f"Browser window action '{action}' completed on {title}."
