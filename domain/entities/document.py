from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class Document:
    id: str
    name: str
    file_name: str
    width: int
    height: int
    created_at: str
    demo: bool = False

    def to_dict(self):
        return asdict(self)
