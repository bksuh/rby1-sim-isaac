"""Reporting must not reward held, upside-down or duplicate-slot sockets."""
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'final')]
import bin_slots
from socket_milestones import measure


def event(t,name):
    return {'time':t,'message':f'  alias_socket: IN BIN (truth (log only): {name} 1.0 mm off, up)'}


class PlacementMilestones(unittest.TestCase):
    def setUp(self):
        self.result={'job_start':100.,'job_end':200.}
        self.parts={name+'_socket':bin_slots.pose(bin_slots.SLOTS[slot],release=0).tolist()
                    for name,slot in zip(('round','square','dual'),('left','right','left2'))}
        self.events=[event(t,n) for t,n in zip((110.,120.,130.),('round','square','dual'))]

    def samples(self,parts=None):
        return [{'time':t+.1,'parts':parts or self.parts} for t in (110.,120.,130.)]

    def test_only_released_parts_count_even_when_other_hand_is_over_slot(self):
        report=measure(self.result,self.events,self.samples())
        self.assertEqual(report['first_three_s'],30.)
        self.assertEqual([c['count'] for c in report['checks']],[1,2,3])

    def test_upside_down_third_part_is_not_a_success(self):
        T=np.array(self.parts['dual_socket']);T[:3,:3]=np.diag([1.,-1.,-1.])
        T[2,3]+=.039;self.parts['dual_socket']=T.tolist()
        self.assertIsNone(measure(self.result,self.events,self.samples())['first_three_s'])

    def test_duplicate_slot_does_not_create_two_successes(self):
        self.parts['dual_socket']=self.parts['round_socket']
        self.assertIsNone(measure(self.result,self.events,self.samples())['first_three_s'])

    def test_missing_recording_is_unknown_not_zero_or_false_success(self):
        report=measure(self.result,self.events,[])
        self.assertEqual(report['state'],'incomplete_gt_coverage')
        self.assertIsNone(report['first_three_s'])

    def test_paired_release_same_time_keeps_first_reach_time(self):
        events=[event(110.,'round'),event(110.,'square'),event(120.,'dual')]
        self.assertEqual(measure(self.result,events,self.samples())['first_three_s'],20.)

    def test_last_post_retreat_sample_can_precede_log_during_idle_wait(self):
        samples=[{'time':t-.01,'parts':self.parts} for t in (110.,120.,130.)]
        report=measure(self.result,self.events,samples)
        self.assertEqual(report['state'],'verified')
        self.assertEqual(report['first_three_s'],30.)


if __name__=='__main__':unittest.main()
