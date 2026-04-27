import uuid
from pathlib import Path
from typing import Iterable, List

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}


async def save_uploaded_files(file, target_dir: Path) -> List[Path]:
    """Save uploaded files to disk and return their paths."""

    target_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[Path] = []

    
        # Get filename safely
    name = getattr(file, "filename", getattr(file, "name", "file"))
    ext = Path(name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        print(f"Skipping unsupported file: {name}")
        

    try:
            # Generate unique filename
            filename = f"{uuid.uuid4().hex[:8]}{ext}"
            output_path = target_dir / filename

            # Read file content
            content = await file.file.read()
            
            # Save file
            with open(output_path, "wb") as f:
                f.write(content)

            saved_files.append(output_path)
            print(f"Saved: {output_path}")

    except Exception as e:
            print(f"Error saving {name}: {e}")

    return saved_files