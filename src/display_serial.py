"""
I2C 16x2 (and 20x4) Character LCD Serial / Wi-Fi UDP Driver & Terminal Emulator.

Formats Romanised Hindi (Hinglish) translations into neat wrapped rows
for HD44780 + PCF8574 I2C displays (defaulting to 16x2).

Modes supported:
1. Wi-Fi UDP: Streams 'T<row0>|<row1>' directly to ESP32-S3 pod (esp32_mic.WifiMic).
2. Hardware Serial: Transmits via COM port / USB-UART / ESP32-S3.
3. Software Terminal HUD: Visualizes the exact 16x2 character LCD in the terminal console.
"""

import queue
import textwrap
import threading
import time
from typing import List, Optional


class CharacterLCD:
    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        mock_mode: bool = True,
        cols: int = 16,
        rows: int = 2,
        udp_mic=None,
    ):
        self.cols = cols
        self.rows = rows
        self.port = port
        self.baudrate = baudrate
        self.mock_mode = mock_mode
        self.serial_conn = None
        self.udp_mic = udp_mic
        self._line_history: List[str] = []
        self._q: queue.Queue = queue.Queue()

        if self.port and not self.mock_mode:
            try:
                import serial

                self.serial_conn = serial.Serial(self.port, self.baudrate, timeout=1)
                time.sleep(1.5)
                print(f"[LCD] Connected to Hardware Serial Display on {self.port} @ {self.baudrate}")
            except Exception as e:
                print(f"[LCD Warning] Could not open serial port {self.port} ({e}). Falling back to HUD emulation.")
                self.serial_conn = None

        threading.Thread(target=self._scroll_worker, daemon=True).start()

    def attach_udp_mic(self, udp_mic):
        """Attach an active WifiMic / SerialMic instance for streaming LCD frames."""
        self.udp_mic = udp_mic

    def format_text(self, text: str, dialect_tag: str = "") -> List[str]:
        """Word-wraps text cleanly for the configured LCD grid (16x2 by default)."""
        clean_text = " ".join(text.split())
        wrapped = textwrap.wrap(clean_text, width=self.cols) or [""]
        if self.rows >= 4:
            header = f"[{dialect_tag[:8].upper()}]" if dialect_tag else "[TACTICAL-HUD]"
            lines = [header.ljust(self.cols)[:self.cols]]
            for i in range(self.rows - 1):
                lines.append((wrapped[i] if i < len(wrapped) else "").ljust(self.cols)[:self.cols])
            return lines[:self.rows]
        return [w.ljust(self.cols)[:self.cols] for w in wrapped]

    def _emit_frame(self, frame_lines: List[str]):
        padded = [ln[:self.cols].ljust(self.cols) for ln in (frame_lines + [""] * self.rows)[:self.rows]]

        # 1. Wi-Fi UDP transmission (ESP32-S3 protocol: 'Trow0|row1')
        if self.udp_mic is not None:
            try:
                payload = "|".join(padded) + "\n"
                self.udp_mic.write(payload.encode("ascii", errors="replace"))
            except Exception as e:
                print(f"[LCD UDP Error] {e}")

        # 2. Hardware Serial transmission
        if self.serial_conn and self.serial_conn.is_open:
            try:
                payload = "\x0c" + "\n".join(padded) + "\n"
                self.serial_conn.write(payload.encode("ascii", errors="ignore"))
            except Exception as e:
                print(f"[LCD Serial Error] {e}")

        # 3. Terminal HUD emulation
        self.render_terminal_lcd(padded)

    def _scroll_worker(self):
        while True:
            line = self._q.get()
            self._line_history.append(line)
            self._line_history = self._line_history[-self.rows :]
            self._emit_frame(self._line_history)
            if not self._q.empty():
                time.sleep(0.65 if self._q.qsize() > 2 else 1.15)

    def display(self, text: str, dialect_tag: str = ""):
        """Queues wrapped lines to scroll smoothly line-by-line on the physical 16x2 LCD."""
        lines = self.format_text(text, dialect_tag=dialect_tag)
        if self.rows == 2:
            for ln in lines:
                self._q.put(ln.strip())
        else:
            self._emit_frame(lines)

    def render_terminal_lcd(self, lines: List[str]):
        border = "+" + "-" * self.cols + "+"
        print(f"\n  [ESP32-S3 {self.cols}x{self.rows} LCD]")
        print(f"  {border}")
        for line in lines:
            print(f"  |{line[:self.cols].ljust(self.cols)}|")
        print(f"  {border}\n")


class CharacterLCD16x2(CharacterLCD):
    def __init__(self, port: Optional[str] = None, baudrate: int = 115200, mock_mode: bool = True, udp_mic=None):
        super().__init__(port=port, baudrate=baudrate, mock_mode=mock_mode, cols=16, rows=2, udp_mic=udp_mic)


class CharacterLCD20x4(CharacterLCD):
    def __init__(self, port: Optional[str] = None, baudrate: int = 115200, mock_mode: bool = True, udp_mic=None):
        super().__init__(port=port, baudrate=baudrate, mock_mode=mock_mode, cols=20, rows=4, udp_mic=udp_mic)


if __name__ == "__main__":
    lcd = CharacterLCD16x2(mock_mode=True)
    sample_translation = "KANTEDAR TAAR KO THEEK SE TAIYAAR KAREN"
    lcd.display(sample_translation, dialect_tag="Sichuan")
    time.sleep(2.5)
