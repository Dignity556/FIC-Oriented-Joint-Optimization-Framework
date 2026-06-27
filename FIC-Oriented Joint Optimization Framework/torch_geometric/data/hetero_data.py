from typing import Dict, Iterable, List, Tuple, Union


class _Storage:
    def __init__(self):
        self._store: Dict[str, object] = {}

    def __getattr__(self, item):
        if item in self._store:
            return self._store[item]
        raise AttributeError(item)

    def __setattr__(self, key, value):
        if key == "_store":
            super().__setattr__(key, value)
        else:
            self._store[key] = value

    def __contains__(self, key):
        return key in self._store

    def keys(self):
        return self._store.keys()


class HeteroData:
    def __init__(self):
        self._node_stores: Dict[str, _Storage] = {}
        self._edge_stores: Dict[Tuple[str, str, str], _Storage] = {}

    def __getitem__(self, item: Union[str, Tuple[str, str, str]]) -> _Storage:
        if isinstance(item, tuple):
            if item not in self._edge_stores:
                self._edge_stores[item] = _Storage()
            return self._edge_stores[item]
        if item not in self._node_stores:
            self._node_stores[item] = _Storage()
        return self._node_stores[item]

    @property
    def node_types(self) -> List[str]:
        return list(self._node_stores.keys())

    @property
    def edge_types(self) -> List[Tuple[str, str, str]]:
        return list(self._edge_stores.keys())

    @property
    def x_dict(self):
        return {
            node_type: store.x
            for node_type, store in self._node_stores.items()
            if "x" in store
        }

    @property
    def edge_index_dict(self):
        return {
            edge_type: store.edge_index
            for edge_type, store in self._edge_stores.items()
            if "edge_index" in store
        }
