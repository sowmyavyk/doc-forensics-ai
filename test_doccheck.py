#!/usr/bin/env python3
"""
Test script for DocCheck Forensic Detection System

Usage:
    python test_doccheck.py
"""

import asyncio
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def test_forensic_service():
    """Test the forensic report service directly"""
    print("=" * 60)
    print("TESTING FORENSIC SERVICE")
    print("=" * 60)
    
    from src.rule_based.services.forensic_service.service import ForensicReportService
    from src.common.models.document import TextRegion, BoundingBox
    
    # Create a test image (simple document)
    import cv2
    import numpy as np
    
    # Create a simple test image
    img = np.ones((800, 600, 3), dtype=np.uint8) * 255
    
    # Add some "text" regions
    cv2.putText(img, "PAN CARD", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(img, "Name: JOHN DOE", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "DOB: 01/01/1990", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Add a "logo" region
    cv2 (500.rectangle(img,, 20), (580, 100), (200, 100, 100), -1)
    
    # Add a "photo" region  
    cv2.rectangle(img, (450, 200), (550, 320), (150, 150, 150), -1)
    
    # Save test image
    test_image_path = "./data/test_doc.jpg"
    os.makedirs("./data", exist_ok=True)
    cv2.imwrite(test_image_path, img)
    
    print(f"Created test image: {test_image_path}")
    
    # Create mock OCR words
    mock_words = [
        TextRegion(
            bbox=BoundingBox(x=50, y=50, width=100, height=30),
            text="PAN",
            confidence=0.95,
            is_handwritten=False
        ),
        TextRegion(
            bbox=BoundingBox(x=50, y=150, width=150, height=20),
            text="Name: JOHN DOE",
            confidence=0.92,
            is_handwritten=False
        ),
        TextRegion(
            bbox=BoundingBox(x=50, y=200, width=120, height=20),
            text="DOB: 01/01/1990",
            confidence=0.88,
            is_handwritten=False
        ),
    ]
    
    # Mock layout result
    class MockLayout:
        logo_regions = [BoundingBox(x=500, y=20, width=80, height=80)]
        photo_region = BoundingBox(x=450, y=200, width=100, height=120)
        text_regions = mock_words
    
    # Initialize service
    service = ForensicReportService()
    
    # Generate report
    print("\nGenerating forensic report...")
    report = await service.generate_report(
        image_path=test_image_path,
        document_type="pan_card",
        ocr_result=type('OCRResult', (), {
            'words': mock_words
        })(),
        layout_result=MockLayout(),
        template_features=None
    )
    
    # Print results
    print("\n" + "=" * 60)
    print("FORENSIC REPORT RESULTS")
    print("=" * 60)
    print(f"\nDecision: {report.decision}")
    print(f"Summary: {report.summary}")
    print(f"Confidence: {report.overall_confidence:.2%}")
    print(f"\nTotal Anomalies: {len(report.anomalies)}")
    
    for i, anomaly in enumerate(report.anomalies, 1):
        print(f"\n{i}. [{anomaly.severity.value}] {anomaly.type.value}")
        print(f"   {anomaly.description}")
        if anomaly.location:
            print(f"   Location: x={anomaly.location.x}, y={anomaly.location.y}, w={anomaly.location.width}, h={anomaly.location.height}")
        print(f"   Confidence: {anomaly.confidence:.2%}")
    
    return report


async def test_template_service():
    """Test the template training service"""
    print("\n" + "=" * 60)
    print("TESTING TEMPLATE SERVICE")
    print("=" * 60)
    
    from src.rule_based.services.template_service.service import TemplateTrainer, TemplateAnalyzer
    import cv2
    import numpy as np
    
    # Create a template image
    img = np.ones((800, 600, 3), dtype=np.uint8) * 255
    cv2.putText(img, "PAN CARD TEMPLATE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(img, "Name: ___________", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    template_path = "./data/template_pan.jpg"
    cv2.imwrite(template_path, img)
    
    # Train template
    trainer = TemplateTrainer()
    template = await trainer.train_on_template(template_path, "pan_card")
    
    print(f"\nTemplate trained for: {template.document_type}")
    print(f"Samples: {template.sample_count}")
    print(f"Features extracted:")
    print(f"  - Image size: {template.features.image_size}")
    print(f"  - Edge density: {template.features.edge_density:.4f}")
    print(f"  - Text regions: {len(template.features.text_regions)}")
    print(f"  - Logo position: {template.features.logo_position}")
    
    # Test classification
    analyzer = TemplateAnalyzer(trainer)
    
    test_img = np.ones((800, 600, 3), dtype=np.uint8) * 255
    cv2.putText(test_img, "SOME TEXT", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    test_path = "./data/test_classify.jpg"
    cv2.imwrite(test_path, test_img)
    
    result = await analyzer.analyze(test_path, "pan_card")
    
    print(f"\nClassification result:")
    Similarity: print(f"  {result.get('similarity_score', 0):.2%}")
    print(f"  Is Forged: {result.get('is_forged', False)}")
    print(f"  Indicators: {result.get('forgery_indicators', [])}")


async def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("DOCCCHECK SYSTEM TEST")
    print("=" * 60 + "\n")
    
    # Test forensic service
    await test_forensic_service()
    
    # Test template service
    await test_template_service()
    
    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
