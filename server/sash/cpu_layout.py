"""Build integer image/text layout on CPU; never cache pixels or model outputs."""
import torch

from sash.special_tokens import VISION_START_ID


def ids_list(ids):
    value = getattr(ids, "_cpu_token_ids", None)
    if value is None:
        value = ids[0].tolist()
        ids._cpu_token_ids = value
    return value


def insert_vision(x, ids, vis, image_token_id):
    tokens = ids_list(ids)
    start = cursor = 0
    while start < len(tokens):
        if tokens[start] != image_token_id:
            start += 1
            continue
        end = start + 1
        while end < len(tokens) and tokens[end] == image_token_id:
            end += 1
        x[0, start:end].copy_(vis[cursor:cursor + end-start])
        cursor += end-start
        start = end
    assert cursor == vis.shape[0]


def install(engine):
    def position_ids(input_ids, grid_thw, start_pos, spatial_merge_size=2):
        tokens = ids_list(input_ids)
        grid = getattr(grid_thw, "_cpu_grid", None)
        if grid is None:
            grid = grid_thw.tolist() if grid_thw is not None else []
        images = iter(grid)
        pos = [[], [], []]
        i, cur = 0, start_pos
        while i < len(tokens):
            for row in pos:
                row.append(cur)
            cur += 1
            image = tokens[i] == VISION_START_ID
            i += 1
            if image:
                t, h, w = next(images)
                h //= spatial_merge_size
                w //= spatial_merge_size
                n = t * h * w
                pos[0].extend([cur] * n)
                pos[1].extend(cur + r for _ in range(t) for r in range(h) for _ in range(w))
                pos[2].extend(cur + c for _ in range(t * h) for c in range(w))
                i += n
                cur += max(h, w)
        assert all(len(row) == len(tokens) for row in pos)
        result = torch.tensor(pos, device=input_ids.device, dtype=torch.long)
        result._next_rope = cur
        return result
    engine.compute_prefill_position_ids = position_ids
