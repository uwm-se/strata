from dataclasses import fields


class ComponentSchema:
    def __init__(self, cls):
        self.cls = cls
        self.name = cls.__name__
        self.fields = [(f.name, f.type) for f in fields(cls)]