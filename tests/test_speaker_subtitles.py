import unittest

from turkce_altyazi.live import Word
from turkce_altyazi.speaker_subtitles import CaptionLedger
from turkce_altyazi.diarization import UNKNOWN


class SpeakerSubtitleTests(unittest.TestCase):
    def test_delayed_label_updates_same_id_without_second_final(self):
        events=[]
        ledger=CaptionLedger(lambda kind,row: events.append((kind,row.id if row else None)))
        ledger('temporary',[Word(0,1,'Merhaba',1.2)],1.2)
        ledger('final',[Word(0,1,'Merhaba',1.2)],2)
        row=ledger.rows[0]
        self.assertEqual(row.labels,[UNKNOWN])
        ledger.update(dict(turns=[[0,1,7]],covered_until=1,ready_at=3))
        self.assertEqual(row.labels,['Kişi 1'])
        self.assertEqual(row.id,1)
        self.assertEqual([e for e in events if e[0]=='final'],[('final',1)])
        self.assertIn(('label_update',1),events)
        self.assertAlmostEqual(row.metrics()['first_latency'],.2)
        self.assertEqual(row.metrics()['final_latency'],1)
        self.assertEqual(row.metrics()['speaker_latency'],2)

    def test_speaker_ids_persist_and_switch_inside_row(self):
        ledger=CaptionLedger(lambda *args: None)
        for i,cluster in enumerate((9,2,9)):
            ledger.update(dict(turns=[[i,i+1,cluster]],covered_until=i+1,ready_at=i+2))
        ledger('final',[Word(0,1,'Bir',1),Word(1,2,'İki',2),Word(2,3,'Üç',3)],4)
        self.assertEqual(ledger.rows[0].labels,['Kişi 1','Kişi 2','Kişi 1'])

    def test_overlap_and_uncovered_word_stay_unknown(self):
        ledger=CaptionLedger(lambda *args: None)
        ledger.update(dict(turns=[[0,1,0],[0,1,1]],covered_until=1,ready_at=2))
        ledger('final',[Word(0,1,'Karışık',2),Word(1,2,'Bekliyor',2)],3)
        self.assertEqual(ledger.rows[0].labels,[UNKNOWN,UNKNOWN])
        self.assertIsNone(ledger.rows[0].metrics()['speaker_ready_at'])

    def test_buffers_are_bounded_and_old_labels_do_not_revert(self):
        ledger=CaptionLedger(lambda *args: None,max_rows=3)
        ledger.update(dict(turns=[[0,1,0]],covered_until=1,ready_at=2))
        ledger('final',[Word(0,1,'Eski',2)],3)
        for i in range(2,300):
            ledger.update(dict(turns=[],covered_until=i,ready_at=i+1))
        self.assertEqual(ledger.rows[0].labels,['Kişi 1'])
        self.assertLess(len(ledger.timeline.coverage),125)
        for i in range(300,305):
            ledger('final',[Word(i,i+1,'Yeni',i+1)],i+2)
        self.assertEqual(len(ledger.rows),3)
