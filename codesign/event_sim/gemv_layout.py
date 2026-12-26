"""Tile geometry shared by the graph projection and Pyra decode models."""
from dataclasses import dataclass
from math import ceil

TILE_BYTES = 1032
DMA_LIMIT = 64 << 10


@dataclass(frozen=True)
class Matrix:
    name: str
    rows: int
    columns: int

    @property
    def tiles(self) -> tuple[int, int]:
        return ceil(self.rows / 32), ceil(self.columns / 64)

    def slabs(self):
        row_tiles, col_tiles = self.tiles
        batch = DMA_LIMIT // (col_tiles * TILE_BYTES)
        if not batch:
            raise ValueError("a W4 row tile exceeds the staging slab size")
        for first in range(0, row_tiles, batch):
            tiles = min(batch, row_tiles - first) * col_tiles
            yield tiles * TILE_BYTES, tiles * 32 * 64
