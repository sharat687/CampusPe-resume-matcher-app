"""CampusPe resume/job matcher: the ML code behind the app.

utils.py does text cleaning and regex parsing, preprocessing.py turns raw text
into structured fields, feature_extraction.py builds the 17 features,
models.py trains the candidate models, evaluation.py scores them, and
predict.py is the function the UI calls.
"""

__version__ = "1.0.0"
__author__ = "CampusPe ML Engineering Team"
