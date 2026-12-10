"""Import EVERY model here.

A model's table is registered in Base.metadata only when its module runs, i.e. when
it's imported. Alembic does `import app.models`, so anything missing from this list
is invisible to it, and autogenerate would write DROP TABLE for it.
"""

from app.models.chat import Chat
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.document_file import DocumentFile
from app.models.message import Message
from app.models.message_source import MessageSource
from app.models.user import User

__all__ = ["Chat", "Chunk", "Document", "DocumentFile", "Message", "MessageSource", "User"]
