from langchain_core.tools import BaseToolkit, tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.agent_toolkits import FileManagementToolkit

import os
import subprocess

from config import WORKSPACE, COMMAND_TIMEOUT_SECONDS, BLOCKING_COMMAND_PATTERNS

os.makedirs(WORKSPACE, exist_ok=True)


# ============================================================
# FILE TOOLS
# ============================================================

file_toolkit = FileManagementToolkit(root_dir=WORKSPACE)
file_tools = file_toolkit.get_tools()


# ============================================================
# WEB SEARCH
# ============================================================

web_search_tool = DuckDuckGoSearchRun()


# ============================================================
# CALCULATOR TOOLS
# ============================================================

@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@tool
def sub(a: float, b: float) -> float:
    """Subtract the second number from the first number."""
    return a - b


@tool
def mult(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


@tool
def div(a: float, b: float) -> float:
    """Divide the first number by the second number."""
    if b == 0:
        raise ValueError("Cannot divide by zero.")
    return a / b


class CalculatorToolkit(BaseToolkit):
    def get_tools(self):
        return [add, sub, mult, div]


calculator_toolkit = CalculatorToolkit()
calculator_tools = calculator_toolkit.get_tools()


# ============================================================
# COMMAND EXECUTION TOOL
# ============================================================

# Commands that start persistent servers or background processes.
# Running these inside the agent loop causes the tool call to hang
# until the COMMAND_TIMEOUT_SECONDS limit is hit on every agent step.
_BLOCKING_PATTERNS = [p.lower() for p in BLOCKING_COMMAND_PATTERNS]

# Commands that could cause irreversible harm to the host system.
_DANGEROUS_PATTERNS = [
    "rm -rf /",
    "rm -rf /*",
    "sudo ",
    "shutdown ",
    "reboot ",
    "mkfs",
    ":(){:|:&};:",
    "chmod -R 777 /",
    "dd if=",
    "curl | sh",
    "curl|sh",
    "wget | sh",
    "wget|sh",
]


@tool
def run_command(command: str) -> str:
    """
    Execute a development or testing shell command inside the workspace.

    Use this tool for commands such as:

    - npm install          (install dependencies)
    - npm run build        (build the project)
    - npm test             (run tests)
    - pytest               (run Python tests)
    - python file.py       (run a Python script)
    - node script.js       (run a Node.js script once)
    - curl API endpoints   (test HTTP endpoints)

    DO NOT use this tool to start persistent servers such as:
    npm start, npm run dev, node server.js, flask run, uvicorn, etc.
    Those commands block indefinitely and are automatically rejected.

    DO NOT use dangerous commands that could harm the host system.

    The command runs with ./workspace as its working directory.
    The tool returns the command, exit code, stdout, and stderr.
    """

    # --------------------------------------------------------
    # Safety check: dangerous patterns
    # --------------------------------------------------------
    normalized = command.lower().replace(" ", "")
    for pattern in _DANGEROUS_PATTERNS:
        if pattern.replace(" ", "") in normalized:
            return (
                "COMMAND BLOCKED FOR SAFETY.\n"
                f"Blocked command: {command}"
            )

    # --------------------------------------------------------
    # Safety check: blocking server patterns & heavy generators
    # --------------------------------------------------------
    command_lower = command.lower().strip()
    for pattern in _BLOCKING_PATTERNS:
        if command_lower.startswith(pattern) or (" " + pattern) in command_lower:
            if "create-react-app" in pattern or "init react" in pattern:
                return (
                    "COMMAND REJECTED: Do NOT run create-react-app or heavy scaffolding generators.\n"
                    f"Rejected command: {command}\n\n"
                    "Instead, create your project files directly by writing package.json, "
                    "index.html, and src/ files using the write_file tool. This is faster, "
                    "reliable, and avoids network timeouts."
                )
            return (
                "COMMAND REJECTED: This command starts a persistent server or "
                "background process which cannot be run inside an agent step.\n"
                f"Rejected command: {command}\n\n"
                "Instead, run build steps (npm run build), tests (npm test), "
                "or syntax checks. Verify the application is correctly built "
                "without starting a live server."
            )

    # --------------------------------------------------------
    # Execute command
    # --------------------------------------------------------
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=WORKSPACE,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
        )

        stdout = result.stdout
        stderr = result.stderr

        # Prevent enormous model context from a single tool result.
        MAX_OUTPUT = 4_000

        if len(stdout) > MAX_OUTPUT:
            stdout = stdout[:MAX_OUTPUT] + "\n...[stdout truncated]"

        if len(stderr) > MAX_OUTPUT:
            stderr = stderr[:MAX_OUTPUT] + "\n...[stderr truncated]"

        return (
            f"COMMAND:\n{command}\n\n"
            f"RETURN CODE:\n{result.returncode}\n\n"
            f"STDOUT:\n{stdout}\n\n"
            f"STDERR:\n{stderr}"
        )

    except subprocess.TimeoutExpired:
        return (
            f"COMMAND:\n{command}\n\n"
            f"RESULT:\nCOMMAND TIMED OUT AFTER {COMMAND_TIMEOUT_SECONDS} SECONDS.\n"
            "If the command starts a server, use build or test commands instead."
        )

    except Exception as exc:
        return (
            f"COMMAND:\n{command}\n\n"
            f"EXECUTION ERROR:\n{str(exc)}"
        )


# ============================================================
# IMAGE GENERATION TOOL
# ============================================================

@tool
def create_image(
    filepath: str,
    width: int = 800,
    height: int = 500,
    title: str = "Image",
    subtitle: str = "",
    bg_color: str = "#2C3E50",
    text_color: str = "#FFFFFF",
) -> str:
    """
    Create a valid image file (JPEG, PNG, WEBP, or SVG) inside the workspace.

    Use this tool whenever your task requires local image assets (such as
    hero banners, restaurant cards, product photos, avatars, or logos)
    referenced in HTML, CSS, or application code.

    Do NOT use write_file to create .jpg or .png files because write_file
    writes plain text which produces corrupt, non-renderable image files.
    Use this tool instead.

    Parameters:
    - filepath: Relative path inside workspace (e.g. 'assets/hero.jpg',
      'assets/restaurant1.jpg', 'images/banner.png', 'assets/icon.svg').
    - width: Width in pixels (default: 800, use 1200 for hero, 400 for thumbnails).
    - height: Height in pixels (default: 500, use 600 for hero, 300 for thumbnails).
    - title: Main title text displayed on the image.
    - subtitle: Optional secondary description or caption.
    - bg_color: Hex color for background (e.g. '#2C3E50', '#E67E22', '#27AE60').
    - text_color: Hex color for text (default: '#FFFFFF').
    """
    try:
        # Sanitize path to remain inside WORKSPACE
        norm_rel = os.path.normpath(filepath).lstrip("/\\")
        full_path = os.path.abspath(os.path.join(WORKSPACE, norm_rel))
        workspace_abs = os.path.abspath(WORKSPACE)

        if not full_path.startswith(workspace_abs):
            return f"ERROR: Filepath '{filepath}' escapes the workspace directory."

        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        ext = os.path.splitext(full_path)[1].lower()

        # --- SVG Generation ---
        if ext == ".svg":
            safe_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            safe_sub = subtitle.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            svg_content = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="{bg_color}"/>
  <text x="50%" y="45%" dominant-baseline="middle" text-anchor="middle" fill="{text_color}" font-family="Arial, sans-serif" font-size="{max(18, width // 22)}px" font-weight="bold">{safe_title}</text>
"""
            if safe_sub:
                svg_content += f"""  <text x="50%" y="60%" dominant-baseline="middle" text-anchor="middle" fill="{text_color}" font-family="Arial, sans-serif" font-size="{max(12, width // 36)}px" opacity="0.85">{safe_sub}</text>\n"""
            svg_content += "</svg>\n"

            with open(full_path, "w", encoding="utf-8") as f:
                f.write(svg_content)

            size = os.path.getsize(full_path)
            return f"SUCCESS: Created valid SVG image at '{filepath}' ({width}x{height}, {size:,} bytes)."

        # --- Binary Image Generation (JPEG, PNG, WEBP, BMP) via Pillow ---
        from PIL import Image, ImageDraw, ImageFont

        # Convert hex colors
        bg = bg_color if bg_color.startswith("#") else f"#{bg_color}"
        fg = text_color if text_color.startswith("#") else f"#{text_color}"

        img = Image.new("RGB", (width, height), color=bg)
        draw = ImageDraw.Draw(img)

        # Draw decorative border/accent
        draw.rectangle([(8, 8), (width - 9, height - 9)], outline=fg, width=2)

        # Draw title and subtitle using default font with positioning
        # Simple centered placement
        title_y = int(height * 0.42)
        sub_y = int(height * 0.58)

        # Estimate text width (approx 6-7px per char for default bitmap font)
        title_text = str(title)
        draw.text((max(20, (width - len(title_text) * 7) // 2), title_y), title_text, fill=fg)

        if subtitle:
            sub_text = str(subtitle)
            draw.text((max(20, (width - len(sub_text) * 6) // 2), sub_y), sub_text, fill=fg)

        fmt_map = {
            ".jpg": "JPEG",
            ".jpeg": "JPEG",
            ".png": "PNG",
            ".webp": "WEBP",
            ".bmp": "BMP",
        }
        fmt = fmt_map.get(ext, "JPEG")

        img.save(full_path, format=fmt, quality=85)
        size = os.path.getsize(full_path)

        return (
            f"SUCCESS: Created valid {fmt} image at '{filepath}' "
            f"({width}x{height}, {size:,} bytes)."
        )

    except Exception as exc:
        return f"ERROR creating image at '{filepath}': {str(exc)}"


# ============================================================
# FINAL TOOL LIST
# ============================================================

tools = (
    file_tools
    + calculator_tools
    + [web_search_tool, run_command, create_image]
)
