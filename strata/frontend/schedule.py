class Schedule:
    def __init__(self):
        self.groups = []

    def group(self, name: str):
        if name not in self.groups:
            self.groups.append(name)

    def add_system(self, fn):
        self.group(fn.__strata_meta__.group)

    def ordered_groups(self, system_irs):
        if not self.groups:
            for system_ir in system_irs:
                self.group(system_ir.group)

        known = set(self.groups)
        missing = [system_ir.group for system_ir in system_irs if system_ir.group not in known]
        if missing:
            missing_display = ", ".join(sorted(set(missing)))
            raise ValueError(f"Systems reference undeclared groups: {missing_display}")

        return [group for group in self.groups if any(system_ir.group == group for system_ir in system_irs)]
