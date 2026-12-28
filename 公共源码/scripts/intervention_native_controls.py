"""Focused manual-intervention controls beside the legacy SenseCraft runner."""

from threading import Event, Lock, Thread, current_thread


class NativeInterventionControls:
    """Forward focused Space and Esc to the intervention controller."""

    def __init__(self, on_key):
        if not callable(on_key):
            raise TypeError("A synchronous intervention key callback is required.")
        self._on_key = on_key
        self._lock = Lock()
        self._ready = Event()
        self._closed = Event()
        self._thread = None
        self._error = None
        self._status = "等待启动推理"
        self._confirm_release = None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def start(self):
        with self._lock:
            if self._thread is not None or self._closed.is_set():
                raise RuntimeError("Start a fresh intervention controls window.")
            self._thread = Thread(target=self._run, name="pi05-intervention-controls", daemon=True)
            self._thread.start()
        if not self._ready.wait(5.0):
            self.close()
            raise RuntimeError("补采操作窗口启动超时。")
        if self._error is not None:
            self.close()
            raise RuntimeError("补采操作窗口启动失败。") from self._error
        return self

    def publish(self, status: str):
        with self._lock:
            self._status = status

    def offer_release(self, confirm_release):
        with self._lock:
            self._confirm_release = confirm_release

    def close(self):
        self._closed.set()
        if self._thread is not None and self._thread is not current_thread():
            self._thread.join(timeout=2.0)

    def _run(self):
        try:
            self._show_window()
        except Exception as error:
            self._error = RuntimeError(str(error))
        finally:
            self._ready.set()

    def _show_window(self):
        import tkinter as tk
        from tkinter import ttk

        root = tk.Tk()
        try:
            root.title("π0.5 人工接管")
            root.minsize(500, 150)
            panel = ttk.Frame(root, padding=16)
            panel.pack(fill="both", expand=True)
            status_text = tk.StringVar(master=root)
            ttk.Label(panel, textvariable=status_text, wraplength=468).pack(anchor="w", pady=(0, 12))
            row = ttk.Frame(panel)
            row.pack(anchor="w", pady=(0, 12))
            ttk.Label(panel, text="Ctrl+C 开始下一轮    Ctrl+V 停止推理").pack(anchor="w")

            def confirm_release():
                with self._lock:
                    confirm = self._confirm_release
                if confirm is not None:
                    confirm()

            release_button = ttk.Button(panel, text="已支撑从臂，确认卸力", command=confirm_release, takefocus=False)

            def forward(key):
                if self._closed.is_set():
                    return
                try:
                    self._on_key(key)
                except Exception as error:
                    self.publish(f"按键处理失败。{error}")

            keys = {"space": "space", "escape": "esc"}
            pressed = set()

            def press(event):
                key = keys.get(event.keysym.lower())
                if key is not None:
                    if key not in pressed:
                        pressed.add(key)
                        forward(key)
                    return "break"

            def release(event):
                key = keys.get(event.keysym.lower())
                if key is not None:
                    pressed.discard(key)
                    return "break"

            tag = "Pi05FocusedIntervention"
            root.bind_class(tag, "<KeyPress>", press)
            root.bind_class(tag, "<KeyRelease>", release)
            root.bind("<FocusOut>", lambda _event: pressed.clear())
            root.bindtags((tag, *root.bindtags()))
            for label, key in (("Space 暂停接管／保存回零", "space"), ("Esc 丢弃", "esc")):
                button = ttk.Button(row, text=label, takefocus=False, command=lambda key=key: forward(key))
                button.bindtags((tag, *button.bindtags()))
                button.pack(side="left", padx=(0, 6))
            # The console's native Stop remains authoritative.
            root.protocol("WM_DELETE_WINDOW", root.iconify)

            def refresh():
                if self._closed.is_set():
                    root.quit()
                    return
                with self._lock:
                    status = self._status
                    offer_release = self._confirm_release is not None
                if status_text.get() != status:
                    status_text.set(status)
                if offer_release and not release_button.winfo_manager():
                    release_button.pack(anchor="w", pady=(8, 0))
                root.after(40, refresh)

            root.after(0, refresh)
            root.after_idle(root.focus_force)
            self._ready.set()
            root.mainloop()
        finally:
            root.destroy()
            # Break the timer's self-reference before leaving the Tk thread.
            refresh = None
