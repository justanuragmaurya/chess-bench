"""Read real games from a (partial) Lichess monthly dump."""
import io, re
import zstandard

TAG = re.compile(r'\[(\w+) "([^"]*)"\]')


def games(path, limit, min_elo=1500, min_base=300):
    """Yield (tags, movetext) for rated, non-bullet games with human players of decent strength."""
    tags, n = {}, 0
    with open(path, "rb") as f:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8", errors="replace")
        for line in text:
            if line.startswith("["):
                m = TAG.match(line)
                if m:
                    tags[m[1]] = m[2]
            elif line.strip():
                if ok(tags, min_elo, min_base):
                    yield tags, line
                    n += 1
                    if n >= limit:
                        return
                tags = {}


def ok(t, min_elo, min_base):
    try:
        return (int(t["WhiteElo"]) >= min_elo and int(t["BlackElo"]) >= min_elo
                and int(t["TimeControl"].split("+")[0]) >= min_base
                and "BOT" not in (t.get("WhiteTitle"), t.get("BlackTitle"))
                and t.get("Termination") in ("Normal", "Time forfeit"))
    except (KeyError, ValueError):
        return False
