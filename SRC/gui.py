"""
Small always-on-top pill at the bottom-center of the screen showing
recording / processing state, now with rounded corners and a live
animation (waveform bars while recording, a pulsing dot trio while
processing).

Built with Tkinter + Canvas rather than GTK4-layer-shell: GNOME's Wayland
compositor does not implement the wlr-layer-shell protocol that
layer-shell overlays need, so that approach silently fails on a stock
Fedora Workstation session. Tk apps run through XWayland automatically,
and XWayland *does* honor override-redirect + always-on-top + explicit
positioning, so this works out of the box on X11 and on GNOME/Wayland.

Rounded corners are drawn manually on a Canvas (Tkinter has no native
rounded-rect widget). On X11/XWayland we use -transparentcolor to make
the corners outside the rounded shape see-through. On platforms that
don't support it the corners fall back to the window background color.
"""

import math  # sin() drives the animation waveforms
import tkinter as tk


class OverlayGUI:
    # --- layout ---------------------------------------------------------
    WIDTH = 280           # pill width in pixels
    HEIGHT = 64           # pill height in pixels
    CORNER_RADIUS = 28    # how round the pill ends are (= HEIGHT/2 = fully round)
    MARGIN_BOTTOM = 60    # distance from the bottom edge of the screen

    # --- colors -----------------------------------------------------------
    BG_IDLE = "#1e1e1e"            # dark gray (unused state)
    BG_RECORDING = "#2a1414"       # dark red tint while recording
    BG_PROCESSING = "#141a2a"      # dark blue tint while transcribing
    FG_TEXT = "#f2f2f2"            # near-white text
    ACCENT_RECORDING = "#ff5c5c"   # red waveform bars
    ACCENT_PROCESSING = "#5c9dff"  # blue pulsing dots
    TRANSPARENT_COLOR = "#ff00ff"  # magic pink: any pixel of this exact color becomes see-through

    # --- animation ----------------------------------------------------
    FRAME_MS = 60  # ~16 fps, plenty smooth for a small pill, cheap on CPU
    BAR_COUNT = 5  # number of waveform bars in the recording animation

    def __init__(self, root: tk.Tk):
        self.root = root
        root.overrideredirect(True)  # no titlebar/border -- "override-redirect": window manager ignores this window entirely
        root.attributes("-topmost", True)  # keep the pill above all other windows
        try:
            root.attributes("-alpha", 0.96)  # slight overall transparency (96% opaque)
        except tk.TclError:
            pass  # alpha transparency not supported everywhere
        try:
            # Pixels painted TRANSPARENT_COLOR become invisible (X11/XWayland only).
            # This is what makes the corners outside the rounded shape disappear.
            root.attributes("-transparentcolor", self.TRANSPARENT_COLOR)
        except tk.TclError:
            pass

        # Paint the whole window background the transparent color: only what we
        # draw on top of it (the rounded rect) will actually be visible.
        root.configure(bg=self.TRANSPARENT_COLOR)

        self.canvas = tk.Canvas(
            root,
            width=self.WIDTH,
            height=self.HEIGHT,
            bg=self.TRANSPARENT_COLOR,   # same trick for the canvas area
            highlightthickness=0,        # remove Tk's focus border
            bd=0,                        # remove canvas border
        )
        self.canvas.pack()               # fill the window with the canvas
        root.withdraw()                  # start hidden; show_* will reveal us later

        self._screen_w = root.winfo_screenwidth()   # screen size, needed for centering
        self._screen_h = root.winfo_screenheight()

        self._anim_job = None  # id of the scheduled after() callback, so it can be cancelled
        self._tick = 0         # frame counter; drives the sine waves over time
        self._state = None  # "recording" | "processing" | None

    # ------------------------------------------------------------------
    # positioning
    # ------------------------------------------------------------------
    def _place_bottom_center(self):
        """Move the window to horizontally-centered, near-bottom of screen."""
        self.root.update_idletasks()  # flush pending geometry calculations first
        x = (self._screen_w - self.WIDTH) // 2                    # centered horizontally
        y = self._screen_h - self.HEIGHT - self.MARGIN_BOTTOM     # 60px above the taskbar area
        self.root.geometry(f"{self.WIDTH}x{self.HEIGHT}+{x}+{y}")  # "WxH+X+Y" geometry string

    # ------------------------------------------------------------------
    # drawing helpers
    # ------------------------------------------------------------------
    def _rounded_rect(self, x1, y1, x2, y2, r, **kwargs):
        """Draw a rectangle with rounded corners as a smoothed polygon.

        x1,y1 = top-left corner; x2,y2 = bottom-right; r = corner radius.
        """
        # Tk's smooth=True draws a spline through these points. Each corner
        # anchor must appear TWICE (once approaching, once leaving) or the
        # spline overshoots and the corner ends up barely rounded / mitered.
        # The list walks clockwise around the shape, pausing at each corner.
        points = [
            x1 + r,
            y1,
            x2 - r,
            y1,
            x2 - r,
            y1,
            x2,
            y1,
            x2,
            y1 + r,
            x2,
            y1 + r,
            x2,
            y2 - r,
            x2,
            y2 - r,
            x2,
            y2,
            x2 - r,
            y2,
            x2 - r,
            y2,
            x1 + r,
            y2,
            x1 + r,
            y2,
            x1,
            y2,
            x1,
            y2 - r,
            x1,
            y2 - r,
            x1,
            y1 + r,
            x1,
            y1 + r,
            x1,
            y1,
            x1 + r,
            y1,
            x1 + r,
            y1,
        ]
        return self.canvas.create_polygon(points, smooth=True, **kwargs)

    def _draw_base(self, bg):
        """Clear the canvas and redraw the rounded pill background."""
        self.canvas.delete("all")  # wipe every drawn item from last frame
        self._rounded_rect(
            1,                     # inset by 1px on each side so nothing clips at the edges
            1,
            self.WIDTH - 1,
            self.HEIGHT - 1,
            self.CORNER_RADIUS,
            fill=bg,               # state-dependent background color
            outline="",            # no border stroke
        )

    # ------------------------------------------------------------------
    # animations
    # ------------------------------------------------------------------
    def _cancel_animation(self):
        """Stop any scheduled animation callback (e.g. when switching states)."""
        if self._anim_job is not None:
            try:
                self.root.after_cancel(self._anim_job)  # unschedule the pending frame
            except tk.TclError:
                pass  # already fired or window gone -- ignore
            self._anim_job = None

    def _animate_recording(self):
        """One frame of the red 'recording' animation; reschedules itself."""
        if self._state != "recording":
            return                       # state changed elsewhere -> stop the loop
        self._draw_base(self.BG_RECORDING)  # repaint background each frame

        # label
        self.canvas.create_text(
            self.WIDTH / 2,              # horizontally centered...
            16,                          # ...near the top of the pill
            text="جاري التسجيل...",       # "Recording..."
            fill=self.FG_TEXT,
            font=("Sans", 11),
        )

        # waveform-style bars, each with its own phase so they don't
        # pulse in lockstep -- reads as a live audio level meter
        bar_w = 6                        # pixel width of one bar
        gap = 10                         # pixel gap between bars
        total_w = self.BAR_COUNT * bar_w + (self.BAR_COUNT - 1) * gap  # 5*6 + 4*10 = 70px
        start_x = (self.WIDTH - total_w) / 2  # center the bar group
        base_y = self.HEIGHT - 14             # bars grow upward from this baseline
        max_h = 22                            # tallest possible bar

        for i in range(self.BAR_COUNT):
            phase = i * 0.9                   # stagger each bar's wave so they move independently
            h = max_h * (0.35 + 0.65 * abs(math.sin(self._tick * 0.18 + phase)))  # oscillates between 35% and 100% of max height
            x0 = start_x + i * (bar_w + gap)  # left edge of this bar
            x1 = x0 + bar_w                   # right edge
            y1 = base_y                       # bottom of the bar
            y0 = base_y - h                   # top moves with the wave
            self._rounded_rect(
                x0,
                y0,
                x1,
                y1,
                bar_w / 2,                    # radius = half width -> capsule-shaped bars
                fill=self.ACCENT_RECORDING,
                outline="",
            )

        self._tick += 1                                   # advance time one frame
        self._anim_job = self.root.after(self.FRAME_MS, self._animate_recording)  # schedule next frame (~16fps loop)

    def _animate_processing(self):
        """One frame of the blue 'processing' animation; reschedules itself."""
        if self._state != "processing":
            return
        self._draw_base(self.BG_PROCESSING)

        self.canvas.create_text(
            self.WIDTH / 2,
            16,
            text="جاري التفريغ والتنظيم...",  # "Transcribing & cleaning..."
            fill=self.FG_TEXT,
            font=("Sans", 11),
        )

        # three dots pulsing in a wave (classic "loading" pattern)
        dot_gap = 22                     # horizontal spacing between dot centers
        start_x = self.WIDTH / 2 - dot_gap    # first dot sits left of center
        base_y = self.HEIGHT - 20             # vertical center of the dots
        base_r = 4                            # smallest dot radius
        max_extra = 3                         # extra radius at peak pulse

        for i in range(3):
            phase = i * 0.8                   # dots pulse one after another
            r = base_r + max_extra * (0.5 + 0.5 * math.sin(self._tick * 0.2 + phase))  # radius breathes between 4 and 7 px
            cx = start_x + i * dot_gap        # center x of this dot
            self.canvas.create_oval(
                cx - r,                       # bounding box of the circle
                base_y - r,
                cx + r,
                base_y + r,
                fill=self.ACCENT_PROCESSING,
                outline="",
            )

        self._tick += 1
        self._anim_job = self.root.after(self.FRAME_MS, self._animate_processing)

    # ------------------------------------------------------------------
    # public API (same surface main.py already calls)
    # ------------------------------------------------------------------
    def show_recording(self):
        """Reveal the pill in red 'recording' mode (called via root.after)."""
        self._cancel_animation()
        self._state = "recording"
        self._tick = 0                                  # restart the wave from zero
        self.root.deiconify()                           # un-hide the window
        self._place_bottom_center()
        self._animate_recording()                       # kick off the frame loop

    def show_processing(self):
        """Switch to blue 'processing' mode (called via root.after)."""
        self._cancel_animation()
        self._state = "processing"
        self._tick = 0
        self.root.deiconify()
        self._place_bottom_center()
        self._animate_processing()

    def hide(self):
        """Hide the pill completely (called via root.after)."""
        self._cancel_animation()
        self._state = None
        self.root.withdraw()                            # window disappears from screen
