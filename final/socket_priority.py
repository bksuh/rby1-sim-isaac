"""Small phase-switch rule, based only on the current perception state."""


def remaining_are_sideways(sockets, in_bin, rest, held=(), limit=2):
    remaining = [name for name in sockets if name not in in_bin]
    return (bool(in_bin) and 1 <= len(remaining) <= limit
            and not any(name in held for name in remaining)
            and all(rest.get(name) == 'side' for name in remaining))


def turnover_alternatives(name, sockets, in_bin, rest, blocked=()):
    """Clear other movable sockets before resorting to a table relay.

    Face-down grasp access can improve when neighbours are removed. A caller
    must retry the relay if no turnover succeeds, so an unreachable neighbour
    cannot permanently suppress this socket.
    """
    return [n for n in sockets if n != name and n not in in_bin and n not in blocked
            and rest.get(n) in ('side', 'standing')]
