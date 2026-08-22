import contextvars
import functools
import time


_timeit_depth = contextvars.ContextVar("_timeit_depth", default=0)


def timeit_depth():
    return max(_timeit_depth.get() - 1, 0)


def timeit_indent(extra_depth=0):
    return "    " * (timeit_depth() + extra_depth)


def format_elapsed(seconds):
    milliseconds_total = int(round(seconds * 1000))
    milliseconds = milliseconds_total % 1000
    seconds_total = milliseconds_total // 1000
    hours, rem = divmod(seconds_total, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}:{milliseconds:03d}"


def timeit(func):
    @functools.wraps(func)
    def wrapper_timeit(*args, **kwargs):
        enabled = (
            kwargs["verbose"] if "verbose" in kwargs else (len(args) > 0 and getattr(args[0], "verbose", False))
        ) > 0

        depth = _timeit_depth.get()
        token = _timeit_depth.set(depth + 1)
        start_time = time.perf_counter()

        if enabled:
            tprint(f"[{func.__name__}] - called")

        try:
            return func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start_time
            if enabled:
                tprint(f"[{func.__name__}] - finish, elapsed {format_elapsed(elapsed)}")
            _timeit_depth.reset(token)

    return wrapper_timeit


def verbose_lru_cache(_func=None, *, maxsize=128, typed=False, ignore_kwargs=()):
    ignore_kwargs = set(ignore_kwargs)

    def decorator(func):
        cached_func = functools.lru_cache(maxsize=maxsize, typed=typed)(func)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            self = args[0] if args else None

            if ignore_kwargs:
                kwargs_for_cache = {key: value for key, value in kwargs.items() if key not in ignore_kwargs}
            else:
                kwargs_for_cache = kwargs

            hits_before = cached_func.cache_info().hits
            value = cached_func(*args, **kwargs_for_cache)
            hits_after = cached_func.cache_info().hits

            if hits_after > hits_before and self is not None and getattr(self, "verbose", False) > 0:
                tprint(f"[{func.__name__}] - lru cache hit")

            return value

        wrapper.cache_info = cached_func.cache_info
        wrapper.cache_clear = cached_func.cache_clear
        wrapper.cache_parameters = cached_func.cache_parameters

        return wrapper

    if _func is None:
        return decorator

    return decorator(_func)


def tprint(*args, extra_depth=0, **kwargs):
    print(f"{timeit_indent(extra_depth)}", end="")
    print(*args, **kwargs)
