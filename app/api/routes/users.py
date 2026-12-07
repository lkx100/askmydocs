from fastapi import APIRouter

from app.api.deps import CurrentUser
from app.schemas.user import UserOut

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/me", response_model=UserOut)
def read_me(current_user: CurrentUser):
    """Who am I? All the work (token check, user lookup) happened in get_current_user."""
    return current_user
