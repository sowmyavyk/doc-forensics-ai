AADHAAR_CARD_KEYWORDS = [
    "aadhaar", "aadhar", "uidai", "unique identification",
    "enrolment", "enrollment", "resident",
    "qr code", " hologram", "official seal"
]

AADHAAR_FIELDS = [
    "name", "father's name", "mother's name", "dob", "date of birth",
    "gender", "male", "female", "address", "pincode", 
    "aadhaar number", "uid", "12 digit"
]

PAN_CARD_KEYWORDS = [
    "permanent account number", "income tax", "pan card", 
    "income tax department", "govt of india"
]

PAN_FIELDS = [
    "name", "father's name", "mother's name", "date of birth", "dob",
    "gender", "male", "female", "signature",
    "pan number", "permanent account number"
]

PASSPORT_KEYWORDS = [
    "passport", "republic of india", "ministry of external affairs",
    "biometric", "machine readable"
]

PASSPORT_FIELDS = [
    "surname", "given name", "nationality", "date of birth", "dob",
    "place of birth", "date of issue", "date of expiry",
    "passport number", "file number", "police station"
]


def detect_document_type_from_ocr(ocr_text: str) -> tuple[str, float, dict]:
    text_lower = ocr_text.lower()
    
    aadhaar_score = 0
    for kw in AADHAAR_CARD_KEYWORDS:
        if kw in text_lower:
            aadhaar_score += 2
    
    for field in AADHAAR_FIELDS:
        if field in text_lower:
            aadhaar_score += 1
    
    pan_score = 0
    for kw in PAN_CARD_KEYWORDS:
        if kw in text_lower:
            pan_score += 2
    
    for field in PAN_FIELDS:
        if field in text_lower:
            pan_score += 1
    
    passport_score = 0
    for kw in PASSPORT_KEYWORDS:
        if kw in text_lower:
            passport_score += 2
    
    for field in PASSPORT_FIELDS:
        if field in text_lower:
            passport_score += 1
    
    scores = {
        "aadhar_card": aadhaar_score,
        "pan_card": pan_score,
        "passport": passport_score,
    }
    
    max_type = max(scores, key=scores.get)
    max_score = scores[max_type]
    
    if max_score == 0:
        return "unknown", 0.0, scores
    
    confidence = min(max_score / 10, 1.0)
    
    return max_type, confidence, scores


def extract_document_fields(ocr_text: str, doc_type: str) -> dict:
    text_lower = ocr_text.lower()
    fields = {}
    
    import re
    
    aadhaar_patterns = [
        r'\d{4}\s?\d{4}\s?\d{4}',
    ]
    for pattern in aadhaar_patterns:
        matches = re.findall(pattern, ocr_text)
        if matches:
            fields["aadhaar_number"] = matches[0]
    
    pan_patterns = [
        r'[A-Z]{5}\d{4}[A-Z]',
    ]
    for pattern in pan_patterns:
        matches = re.findall(pattern, ocr_text)
        if matches:
            fields["pan_number"] = matches[0]
    
    name_patterns = [
        r'(?:name|resident)[\s:]+([A-Z\s]+)',
    ]
    for pattern in name_patterns:
        matches = re.findall(pattern, ocr_text, re.IGNORECASE)
        if matches:
            fields["name"] = matches[0].strip()
    
    dob_patterns = [
        r'(?:dob|date of birth)[\s:]+(\d{2}[-/]\d{2}[-/]\d{4})',
        r'(\d{2}[-/]\d{2}[-/]\d{4})',
    ]
    for pattern in dob_patterns:
        matches = re.findall(pattern, ocr_text, re.IGNORECASE)
        if matches:
            fields["date_of_birth"] = matches[0]
    
    return fields
