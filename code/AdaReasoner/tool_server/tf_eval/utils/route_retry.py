ROUTES = ("answer_only", "text_only", "tool_only", "image_editing")
DEFAULT_MAX_ATTEMPTS = 32


def check_routes(routes):
    routes = tuple(routes)
    unknown = [route for route in routes if route not in ROUTES]
    if unknown or not routes or len(set(routes)) != len(routes):
        raise ValueError(f"retry routes must be distinct routes of {ROUTES}, got {routes!r}")
    return routes


def trajectory_route(conversation, event_trace=(), final_answer=None):
    if final_answer == "GENERATION_ERROR":
        return None
    first_text = None
    for turn in conversation:
        role, kind, content = turn.get("role"), turn.get("type"), turn.get("content")
        if role == "assistant":
            if kind == "generated_image":
                return "image_editing"
            if kind == "text" and first_text is None:
                first_text = str(content)
        elif role == "user" and kind == "text" and first_text is not None:
            return "tool_only" if str(content).startswith("<tool_result>") else None
    if first_text is None or any(event.get("action") == "abandon_question" for event in event_trace):
        return None
    return "text_only" if "<think>" in first_text else "answer_only"


class RouteRetry:
    def __init__(self, targets, max_attempts=DEFAULT_MAX_ATTEMPTS, fallback=False):
        self.targets = check_routes(targets)
        self.max_attempts = int(max_attempts)
        if self.max_attempts < 1:
            raise ValueError("retry attempts must be positive")
        self.attempt = 0
        self.attempts = []
        self.kept = {}
        self.first = None
        self.spent = False
        self.fallback = bool(fallback)
        self.forcing = None
        self.forced = []

    def missing(self):
        return [route for route in self.targets if route not in self.kept]

    def unwanted(self, route):
        return self.forcing is None and self.attempt > 0 and route in ROUTES and route not in self.missing()

    def discard(self, route):
        self.attempts.append({"attempt": self.attempt, "route": route, "status": "stopped"})

    def record(self, route, result):
        if self.forcing is not None:
            keep = route == self.forcing
            status = "forced" if keep else "forced_off_route"
            self.forced.append(self.forcing)
        else:
            keep = route in self.missing()
            status = "kept" if keep else "finished"
        self.attempts.append({"attempt": self.attempt, "route": route, "status": status})
        if self.attempt == 0:
            self.first = result
        if keep:
            self.kept[route] = {"attempt": self.attempt}
            if self.forcing is not None:
                self.kept[route]["forced"] = True
            if self.attempt:
                self.kept[route]["results"] = result

    def advance(self):
        missing = self.missing()
        if not missing:
            return False
        if self.forcing is None and self.attempt + 1 < self.max_attempts:
            self.attempt += 1
            return True
        left = [route for route in missing if route not in self.forced] if self.fallback else []
        self.forcing = left[0] if left else None
        if self.forcing is None:
            return False
        self.attempt += 1
        return True

    def result(self):
        return {**self.first, "route_retry": {
            "targets": list(self.targets), "max_attempts": self.max_attempts,
            "fallback": self.fallback, "attempts": self.attempts, "kept": self.kept, "missing": self.missing()}}


def split_routes(rows):
    first, by_route = [], {}
    for row in rows:
        retry = row["results"].get("route_retry")
        if retry is None:
            raise ValueError(f"{row['idx']} has no route_retry record")
        kept = {route: {key: value for key, value in entry.items() if key != "results"}
                for route, entry in retry["kept"].items()}
        plain = {key: value for key, value in row["results"].items() if key != "route_retry"}
        first.append({**row, "results": {**plain, "route_retry": {**retry, "kept": kept}}})
        for route in retry["targets"]:
            by_route.setdefault(route, [])
        for route, entry in retry["kept"].items():
            by_route[route].append({**row, "results": {**entry.get("results", plain),
                                                       "route_attempt": entry["attempt"],
                                                       "route_forced": bool(entry.get("forced"))}})
    return first, by_route
