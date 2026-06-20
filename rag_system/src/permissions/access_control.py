"""Permission / access control module.

Rules:
  - user_level >= resource.min_level  to access
  - dept_id match or resource.dept_id == '*' (public)
"""

from dataclasses import dataclass

from src.config import get_config


@dataclass
class AccessResult:
    allowed: bool
    reason: str = ""


class AccessControl:
    """Validates user permissions against resource requirements."""

    def validate_faq_access(
        self,
        faq_dept_id: str,
        faq_min_level: int,
        user_dept_id: str,
        user_level: int,
    ) -> bool:
        """Check if user can access a FAQ entry."""
        result = self.check(faq_dept_id, faq_min_level, user_dept_id, user_level)
        return result.allowed

    def validate_document_access(
        self,
        doc_dept_id: str,
        doc_min_level: int,
        user_dept_id: str,
        user_level: int,
    ) -> bool:
        """Check if user can access a document (Milvus result)."""
        result = self.check(doc_dept_id, doc_min_level, user_dept_id, user_level)
        return result.allowed

    def check(
        self,
        resource_dept_id: str,
        resource_min_level: int,
        user_dept_id: str,
        user_level: int,
    ) -> AccessResult:
        """Core permission check.

        - dept_id must match, or resource is public ('*')
        - user_level must be >= resource_min_level
        """
        config = get_config()

        # Validate user_level range
        if user_level not in config.PERMISSION_LEVELS:
            return AccessResult(False, f"Invalid user_level: {user_level}")

        # Dept check: '*' means public, otherwise must match
        if resource_dept_id != "*" and resource_dept_id != user_dept_id:
            return AccessResult(
                False,
                f"Dept mismatch: resource={resource_dept_id} user={user_dept_id}",
            )

        # Level check
        if user_level < resource_min_level:
            return AccessResult(
                False,
                f"Level insufficient: need {resource_min_level}, have {user_level}",
            )

        return AccessResult(True)

    def filter_documents(
        self,
        documents: list[dict],
        user_dept_id: str,
        user_level: int,
    ) -> list[dict]:
        """Filter a list of Milvus documents by access permissions."""
        return [
            doc
            for doc in documents
            if self.validate_document_access(
                doc.get("dept_id", "*"),
                doc.get("min_level", 1),
                user_dept_id,
                user_level,
            )
        ]
