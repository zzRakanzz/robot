"""Content-identity cache around the unchanged actual multi-cycle gate.

Every hit still checks every packet member's SHA256. No mtime/q approximation,
distance cache, historical inference, or geometry query is used. Returned data
is defensively copied so callers cannot alter the admitted private snapshot.
"""
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
import shared_verified_batch as legacy
import shared_verified_batch_multi as multi

PRODUCT_SCENARIO_ID='4d2853b5b7ba144b2cb5064a9f44dcb89111e75705d2a3cd027f7de76fbbb26e'
IMPLEMENTATIONS={
    'shared_verified_batch.py':'f2ea0b2dd92afb4c6b3d6d0423efd517bc9a6fad14948fcad5a17c2353dbf60e',
    'shared_verified_batch_multi.py':'e3aea28faba5aee1043b8bef7840301953516f492c919860bc0749ab907e97bd',
    'shared_route_start_delay.py':'015d85b84e0a517d46f5c3940b2822124ed7e0c7ef45bd43ccb7ca27adad94ff',
    'shared_rail_station_profile.py':'3221b9242fa33ec6a5bcf1354b5e833528d7170d86f7200c548596b9fa1aa780',
    'source_station_profile.py':'f30d6128e509998a702a350b50dce16aed9471150ed39da468bf417160518ed7',
}
_CACHE=OrderedDict()
_COUNTS=dict(cold_admissions=0,cache_hits=0,invalidations=0,content_hash_checks=0)

class CachedVerifiedBatchStore(multi.MultiVerifiedBatchStore):
    def __init__(self,scenario,root=None,*,expected_index_sha256=multi.INDEX_SHA256,index_name='index_multi_v002.json'):
        super().__init__(scenario,root,expected_index_sha256=expected_index_sha256)
        legacy.require(index_name in ('index_multi_v002.json','index_multi_v002.staged.json'),'只允许登记索引')
        self.index_name=index_name

    def diagnostics(self):
        return dict(_COUNTS,entries=len(_CACHE),maximum_entries=2,
            validation='full SHA256 of every member on every hit; full gate on miss',
            return_policy='defensive deep copy',geometry_queries=0)

    def _index(self):
        legacy.require(self.scenario.scenario_id==PRODUCT_SCENARIO_ID,'场景版本改变，请重新登记已验批次')
        for name,expected in IMPLEMENTATIONS.items():
            legacy.require(legacy.digest(Path(__file__).with_name(name))==expected,'已验批次实现改变，请重启并重新登记')
        legacy.require(legacy.digest(Path(__file__).with_name('station_scenario.py'))==self.scenario.record['adapter_sha256'],
            '场景适配实现改变，请重新读取场景')
        legacy.require(legacy.digest(self.root/'index.json')==legacy.INDEX_SHA256,'原单任务登记索引改变')
        path=self.root/self.index_name
        legacy.require(legacy.digest(path)==self.index_pin,'批次索引内容改变')
        return legacy.read(path)

    def load(self,batch_id):
        key=(str(self.root.resolve()),self.index_name,self.scenario.scenario_id,batch_id,self.index_pin)
        try:
            index=self._index();record=next((r for r in index['batches'] if r['batch_id']==batch_id),None)
            legacy.require(record is not None,'没有该已验批次')
            path=legacy.local_file(self.root,record);manifest=legacy.read(path)
            legacy.require(legacy.fingerprint(manifest)==batch_id,'批次编号改变')
            # Reopen and hash content, even when its timestamp and size did not change.
            for member in manifest['files'].values():
                legacy.local_file(path.parent,member);_COUNTS['content_hash_checks']+=1
            identity=legacy.fingerprint(dict(manifest=manifest,
                active_profile=self.scenario.profile.to_dict(),source_profile=self.scenario.source_profile.to_dict(),
                scenario=self.scenario.record,implementations=IMPLEMENTATIONS))
            previous=_CACHE.get(key)
            if previous is not None and previous[0]==identity:
                _CACHE.move_to_end(key);_COUNTS['cache_hits']+=1
                return manifest,deepcopy(previous[1])
            if previous is not None:
                del _CACHE[key];_COUNTS['invalidations']+=1
            if manifest['schema']=='verified_shared_common_clock_package/v1':
                manifest,docs=legacy.VerifiedBatchStore(self.scenario,self.root).load(batch_id)
            else:
                docs=multi.validate_multi_packet(path.parent,manifest,self.scenario)
            _CACHE[key]=(identity,docs);_CACHE.move_to_end(key)
            while len(_CACHE)>2:_CACHE.popitem(last=False)
            _COUNTS['cold_admissions']+=1
            return manifest,deepcopy(docs)
        except Exception:
            if key in _CACHE:del _CACHE[key];_COUNTS['invalidations']+=1
            raise

    def catalog(self):
        index=self._index()
        return sorted([self.summary(r['batch_id'],*self.load(r['batch_id'])) for r in index['batches']],
                      key=lambda b:(-b['covered_count'],b['batch_id']))
