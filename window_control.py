"""
==========================================================
Window Control
----------------------------------------------------------
Unified Window Management Layer
==========================================================
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pygetwindow as gw


class WindowControl:
    """
    Centralized Windows window management.

    Responsibilities:
        - List open windows
        - Find windows by title
        - Check whether a window exists
        - Activate windows
        - Minimize windows
        - Maximize windows
        - Restore windows
        - Close windows
        - Return window information
        - Provide diagnostics/status

    This class does not manage processes.
    """

    def __init__(self):
        self.loaded = True
        print("Window Control Loaded")

    # ======================================================
    # INTERNAL TITLE VALIDATION
    # ======================================================

    @staticmethod
    def _valid_title(title: Optional[str]) -> bool:
        return (
            isinstance(title, str)
            and bool(title.strip())
        )

    # ======================================================
    # GET ALL WINDOWS
    # ======================================================

    def get_all_windows(self) -> List[str]:
        """
        Return titles of all visible/non-empty windows.
        """

        try:
            windows = []

            for window in gw.getAllWindows():

                try:
                    title = window.title

                    if (
                        isinstance(title, str)
                        and title.strip()
                    ):
                        windows.append(title.strip())

                except Exception:
                    continue

            return windows

        except Exception:
            return []

    # ======================================================
    # GET WINDOW OBJECT
    # ======================================================

    def get_window(self, title: str):
        """
        Return the first matching pygetwindow object.
        """

        if not self._valid_title(title):
            return None

        try:
            windows = gw.getWindowsWithTitle(
                title.strip()
            )

            return windows[0] if windows else None

        except Exception:
            return None

    # ======================================================
    # FIND WINDOW
    # ======================================================

    def find_window(self, title: str):
        """
        Find a window by title.
        """

        return self.get_window(title)

    # ======================================================
    # WINDOW EXISTS
    # ======================================================

    def is_window_open(self, title: str) -> bool:
        """
        Check whether a matching window exists.
        """

        return self.find_window(title) is not None

    # ======================================================
    # ACTIVATE WINDOW
    # ======================================================

    def activate_window(self, title: str) -> bool:
        """
        Bring a window to the foreground.
        """

        window = self.find_window(title)

        if window is None:
            return False

        try:

            if getattr(window, "isMinimized", False):
                try:
                    window.restore()
                except Exception:
                    pass

            window.activate()
            return True

        except Exception:
            return False

    # ======================================================
    # MINIMIZE WINDOW
    # ======================================================

    def minimize_window(self, title: str) -> bool:
        """
        Minimize a window.
        """

        window = self.find_window(title)

        if window is None:
            return False

        try:
            window.minimize()
            return True

        except Exception:
            return False

    # ======================================================
    # MAXIMIZE WINDOW
    # ======================================================

    def maximize_window(self, title: str) -> bool:
        """
        Maximize a window.
        """

        window = self.find_window(title)

        if window is None:
            return False

        try:
            window.maximize()
            return True

        except Exception:
            return False

    # ======================================================
    # RESTORE WINDOW
    # ======================================================

    def restore_window(self, title: str) -> bool:
        """
        Restore a minimized/maximized window.
        """

        window = self.find_window(title)

        if window is None:
            return False

        try:
            window.restore()
            return True

        except Exception:
            return False

    # ======================================================
    # CLOSE WINDOW
    # ======================================================

    def close_window(self, title: str) -> bool:
        """
        Close a window gracefully.
        """

        window = self.find_window(title)

        if window is None:
            return False

        try:
            window.close()
            return True

        except Exception:
            return False

    # ======================================================
    # WINDOW INFORMATION
    # ======================================================

    def get_window_info(
        self,
        title: str
    ) -> Optional[Dict[str, Any]]:
        """
        Return detailed information about a window.
        """

        window = self.find_window(title)

        if window is None:
            return None

        try:

            return {
                "title": getattr(
                    window,
                    "title",
                    ""
                ),

                "left": getattr(
                    window,
                    "left",
                    None
                ),

                "top": getattr(
                    window,
                    "top",
                    None
                ),

                "width": getattr(
                    window,
                    "width",
                    None
                ),

                "height": getattr(
                    window,
                    "height",
                    None
                ),

                "is_minimized": getattr(
                    window,
                    "isMinimized",
                    None
                ),

                "is_maximized": getattr(
                    window,
                    "isMaximized",
                    None
                ),

                "is_active": getattr(
                    window,
                    "isActive",
                    None
                ),
            }

        except Exception:
            return None

    # ======================================================
    # ALIAS: WINDOW INFORMATION
    # ======================================================

    def window_info(
        self,
        title: str
    ) -> Optional[Dict[str, Any]]:

        return self.get_window_info(title)

    # ======================================================
    # COUNT WINDOWS
    # ======================================================

    def get_window_count(self) -> int:
        """
        Return number of non-empty window titles.
        """

        return len(
            self.get_all_windows()
        )

    # ======================================================
    # STATUS
    # ======================================================

    def get_status(self) -> Dict[str, Any]:
        """
        Return module diagnostics.
        """

        windows = self.get_all_windows()

        return {
            "loaded": self.loaded,
            "window_count": len(windows),
            "pygetwindow": True
        }

    # ======================================================
    # COMMON ALIASES
    # ======================================================

    def activate(self, title: str) -> bool:
        return self.activate_window(title)

    def minimize(self, title: str) -> bool:
        return self.minimize_window(title)

    def maximize(self, title: str) -> bool:
        return self.maximize_window(title)

    def restore(self, title: str) -> bool:
        return self.restore_window(title)

    def close(self, title: str) -> bool:
        return self.close_window(title)

    def is_open(self, title: str) -> bool:
        return self.is_window_open(title)