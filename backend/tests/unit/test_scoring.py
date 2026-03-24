import pytest
from uuid import uuid4
from app.services.scoring.service import ScoringService

def test_scoring_mapping():
    shot_id = uuid4()
    
    # Test Corners (5 points)
    score_ul = ScoringService.get_score(shot_id, "upper_left")
    assert score_ul.numeric_value == 5
    assert score_ul.category == "corner"
    assert score_ul.is_goal == True
    
    # Test Center (1 point)
    score_c = ScoringService.get_score(shot_id, "center")
    assert score_c.numeric_value == 1
    
    # Test Out of Goal (0 points)
    score_out = ScoringService.get_score(shot_id, "out_of_goal")
    assert score_out.numeric_value == 0
    assert score_out.is_goal == False

def test_scoring_case_insensitivity():
    shot_id = uuid4()
    score = ScoringService.get_score(shot_id, " UPPER_RIGHT ")
    assert score.numeric_value == 5
