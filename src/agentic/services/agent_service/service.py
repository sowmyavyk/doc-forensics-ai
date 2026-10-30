"""
Agentic AI System for Document Forgery Detection

Multi-agent architecture:
- Orchestrator Agent: Coordinates workflow
- Feature Extraction Agent: Uses existing services
- Verification Agent: Cross-checks findings
- Explainability Agent: Generates human-readable reports
- Learning Agent: Improves over time

Based on VILLAIN and Terminators frameworks
"""

import asyncio
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
import uuid
import json

from src.common.core.logging import get_logger
from src.common.database_service.service import GraphQLService

logger = get_logger(__name__)


@dataclass
class AgentMemory:
    """Agent memory entry"""
    agent_id: str
    memory_type: str  # SHORT_TERM, LONG_TERM, EPISODIC, SEMANTIC
    content: dict
    importance: float = 0.5


@dataclass
class AgentAction:
    """Action taken by an agent"""
    agent_name: str
    action_type: str
    input_data: dict
    output_data: dict
    confidence: float
    timestamp: str


@dataclass
class WorkflowResult:
    """Complete workflow result"""
    workflow_id: str
    decision: str  # APPROVED, REJECTED, NEEDS_REVIEW
    confidence: float
    requires_human_review: bool
    report: dict
    agent_actions: List[AgentAction]


class OrchestratorAgent:
    """
    Orchestrator Agent - The Conductor
    Coordinates the entire forgery detection workflow
    """
    
    def __init__(self, db: GraphQLService):
        self.db = db
        self.workflows = {}
    
    async def create_workflow(
        self,
        document_path: str,
        template_id: Optional[str] = None,
        document_type: Optional[str] = None,
    ) -> str:
        """Create a new analysis workflow"""
        
        workflow_id = str(uuid.uuid4())
        
        workflow = {
            "id": workflow_id,
            "document_path": document_path,
            "template_id": template_id,
            "document_type": document_type,
            "status": "INITIATED",
            "created_at": datetime.utcnow().isoformat(),
            "agents_involved": ["orchestrator"],
            "findings": {},
        }
        
        self.workflows[workflow_id] = workflow
        
        # Store in database
        self.db.store_agent_memory(
            agent_id="orchestrator",
            memory_type="EPISODIC",
            memory_key=f"workflow_{workflow_id}",
            content=workflow,
            importance=0.9,
        )
        
        logger.info("workflow_created", workflow_id=workflow_id)
        
        return workflow_id
    
    async def coordinate(
        self,
        workflow_id: str,
        services: Dict,
        findings: Dict,
    ) -> WorkflowResult:
        """Coordinate agents and make final decision"""
        
        workflow = self.workflows.get(workflow_id)
        if not workflow:
            raise ValueError(f"Workflow {workflow_id} not found")
        
        workflow["status"] = "COMPLETED"
        workflow["findings"] = findings
        
        # Store final workflow
        self.db.store_agent_memory(
            agent_id="orchestrator",
            memory_type="EPISODIC",
            memory_key=f"workflow_{workflow_id}_complete",
            content=workflow,
            importance=0.9,
        )
        
        # Compile results
        agent_actions = []
        
        # Calculate overall confidence
        confidences = []
        
        if findings.get("tamper"):
            confidences.append(findings["tamper"].get("confidence", 0.5))
        
        if findings.get("signature"):
            confidences.append(findings["signature"].get("confidence", 0.5))
        
        if findings.get("fusion"):
            confidences.append(findings["fusion"].get("forgery_probability", 0.5))
        
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5
        
        # Make decision
        if avg_confidence > 0.7:
            decision = "REJECTED"
            requires_review = False
        elif avg_confidence > 0.4:
            decision = "NEEDS_REVIEW"
            requires_review = True
        else:
            decision = "APPROVED"
            requires_review = False
        
        return WorkflowResult(
            workflow_id=workflow_id,
            decision=decision,
            confidence=avg_confidence,
            requires_human_review=requires_review,
            report=self._generate_report(findings),
            agent_actions=agent_actions,
        )
    
    def _generate_report(self, findings: Dict) -> dict:
        """Generate final report from all findings"""
        
        report = {
            "summary": "",
            "anomalies": [],
            "confidence_breakdown": {},
            "recommendations": [],
        }
        
        # Summarize findings
        if findings.get("tamper"):
            tamper = findings["tamper"]
            if tamper.get("tamper_confidence", 0) > 0.5:
                report["anomalies"].append({
                    "type": "tampering",
                    "severity": "high" if tamper["tamper_confidence"] > 0.7 else "medium",
                    "details": f"Tampering confidence: {tamper['tamper_confidence']:.2f}",
                })
        
        if findings.get("signature"):
            sig = findings["signature"]
            if not sig.get("verified", True):
                report["anomalies"].append({
                    "type": "signature",
                    "severity": "high",
                    "details": "Signature verification failed",
                })
        
        if findings.get("fusion"):
            fusion = findings["fusion"]
            report["confidence_breakdown"]["fusion"] = fusion.get("forgery_probability", 0)
        
        # Generate summary
        if report["anomalies"]:
            report["summary"] = f"Found {len(report['anomalies'])} anomalies in document"
        else:
            report["summary"] = "Document appears authentic"
        
        return report


class VerificationAgent:
    """
    Verification Agent - The Skeptic
    Verifies each finding with confidence scoring
    """
    
    def __init__(self, db: GraphQLService):
        self.db = db
    
    async def verify(
        self,
        findings: Dict,
        template: Optional[dict] = None,
    ) -> Dict[str, Dict]:
        """Verify each finding and assign labels"""
        
        results = {}
        
        # Verify tamper findings
        if "tamper" in findings:
            tamper = findings["tamper"]
            confidence = tamper.get("tamper_confidence", 0)
            
            if confidence > 0.7:
                results["tamper"] = {
                    "label": "CONTRADICTED",
                    "confidence": confidence,
                    "reason": "High tampering confidence detected"
                }
            elif confidence > 0.4:
                results["tamper"] = {
                    "label": "UNVERIFIABLE",
                    "confidence": confidence,
                    "reason": "Moderate tampering indicators"
                }
            else:
                results["tamper"] = {
                    "label": "SUPPORTED",
                    "confidence": 1 - confidence,
                    "reason": "No significant tampering detected"
                }
        
        # Verify signature
        if "signature" in findings:
            sig = findings["signature"]
            
            if not sig.get("verified", True):
                results["signature"] = {
                    "label": "CONTRADICTED",
                    "confidence": sig.get("confidence", 0.5),
                    "reason": "Signature verification failed"
                }
            else:
                results["signature"] = {
                    "label": "SUPPORTED",
                    "confidence": sig.get("confidence", 0.5),
                    "reason": "Signature verified"
                }
        
        # Log verification results
        self.db.store_agent_memory(
            agent_id="verifier",
            memory_type="EPISODIC",
            memory_key=f"verification_{datetime.utcnow().isoformat()}",
            content=results,
            importance=0.8,
        )
        
        return results


class ExplainabilityAgent:
    """
    Explainability Agent - The Translator
    Generates human-readable explanations
    """
    
    def __init__(self, db: GraphQLService):
        self.db = db
    
    async def generate_report(
        self,
        findings: Dict,
        verification: Dict,
        decision: str,
    ) -> Dict:
        """Generate business-readable report"""
        
        report = {
            "summary": self._summarize_findings(findings, verification, decision),
            "anomalies": [],
            "confidence_breakdown": {},
            "recommendations": [],
            "technical_details": {},
        }
        
        # Format anomalies
        for feature, result in verification.items():
            if result.get("label") == "CONTRADICTED":
                report["anomalies"].append({
                    "feature": feature,
                    "expected": "Authentic pattern",
                    "found": "Anomalous pattern",
                    "explanation": result.get("reason", "Verification failed"),
                    "severity": "high" if result.get("confidence", 0) > 0.7 else "medium",
                })
        
        # Confidence breakdown
        for feature, data in findings.items():
            if isinstance(data, dict) and "confidence" in data:
                report["confidence_breakdown"][feature] = data["confidence"]
        
        # Recommendations
        if decision == "REJECTED":
            report["recommendations"].append("Manual review recommended")
            report["recommendations"].append("Verify document source")
        elif decision == "NEEDS_REVIEW":
            report["recommendations"].append("Additional verification needed")
        
        # Technical details
        report["technical_details"] = {
            "verification_labels": verification,
            "analysis_timestamp": datetime.utcnow().isoformat(),
        }
        
        return report
    
    def _summarize_findings(
        self,
        findings: Dict,
        verification: Dict,
        decision: str,
    ) -> str:
        """Generate human-readable summary"""
        
        contradicted = sum(
            1 for v in verification.values() 
            if v.get("label") == "CONTRADICTED"
        )
        
        if decision == "APPROVED":
            return "Document appears authentic based on all verification checks."
        elif decision == "REJECTED":
            return f"Document flagged as potentially forged. {contradicted} critical issues found."
        else:
            return f"Document requires manual review. {contradicted} areas need verification."


class LearningAgent:
    """
    Learning Agent - Improves over time
    Records patterns and adjusts confidence
    """
    
    def __init__(self, db: GraphQLService):
        self.db = db
    
    async def learn(
        self,
        document_path: str,
        findings: Dict,
        decision: str,
        user_feedback: Optional[Dict] = None,
    ):
        """Learn from analysis and user feedback"""
        
        # Extract pattern
        pattern = self._extract_pattern(findings, decision)
        
        # Record learning
        success = decision == "APPROVED" or decision == user_feedback.get("correct", True)
        
        self.db.record_learning(
            pattern=pattern,
            success=success,
            confidence_adjustment=0.01 if success else -0.01,
        )
        
        logger.info("learning_recorded", pattern=pattern[:50], success=success)
    
    def _extract_pattern(self, findings: Dict, decision: str) -> str:
        """Extract pattern string from findings"""
        
        pattern_parts = []
        
        if findings.get("tamper"):
            conf = findings["tamper"].get("tamper_confidence", 0)
            pattern_parts.append(f"tamper_{int(conf*10)}")
        
        if findings.get("signature"):
            verified = findings["signature"].get("verified", True)
            pattern_parts.append(f"sig_{'ok' if verified else 'fail'}")
        
        pattern_parts.append(f"decision_{decision}")
        
        return "|".join(pattern_parts)
    
    async def get_improvements(self) -> List[Dict]:
        """Get learned patterns for improvement"""
        
        return self.db.get_popular_patterns(days=30)


class AgenticForgeryDetectionSystem:
    """
    Complete agentic system for document forgery detection
    """
    
    def __init__(self):
        self.db = GraphQLService()
        
        self.orchestrator = OrchestratorAgent(self.db)
        self.verifier = VerificationAgent(self.db)
        self.explainer = ExplainabilityAgent(self.db)
        self.learner = LearningAgent(self.db)
    
    async def process_document(
        self,
        document_path: str,
        services: Dict,
        template_id: Optional[str] = None,
        document_type: Optional[str] = None,
    ) -> WorkflowResult:
        """Process document through agentic workflow"""
        
        # Step 1: Create workflow
        workflow_id = await self.orchestrator.create_workflow(
            document_path=document_path,
            template_id=template_id,
            document_type=document_type,
        )
        
        findings = {}
        
        # Step 2: Run services in parallel (feature extraction)
        if services.get("tamper_service"):
            findings["tamper"] = await services["tamper_service"].detect_tampering(document_path)
        
        if services.get("signature_service"):
            findings["signature"] = await services["signature_service"].verify(
                document_path, 
                document_type or "unknown"
            )
        
        if services.get("fusion_service"):
            findings["fusion"] = await services["fusion_service"].fuse(
                layout_result=None,
                ocr_result=None,
                tamper_result=findings.get("tamper"),
                structure_result=None,
                image_path=document_path,
            )
        
        # Step 3: Verification
        template = None
        if template_id:
            template_record = self.db.get_template(template_id)
            template = template_record.__dict__ if template_record else None
        
        verification = await self.verifier.verify(findings, template)
        
        # Step 4: Get template from database if needed
        if not document_type and template:
            document_type = template.get("document_type")
        
        # Step 5: Orchestrator makes decision
        result = await self.orchestrator.coordinate(workflow_id, services, findings)
        
        # Step 6: Generate explanation
        report = await self.explainer.generate_report(
            findings=findings,
            verification=verification,
            decision=result.decision,
        )
        
        result.report = report
        
        # Step 7: Learning
        await self.learner.learn(document_path, findings, result.decision)
        
        # Store analysis in database
        self.db.create_analysis({
            "document_id": workflow_id,
            "template_id": template_id,
            "document_type": document_type or "UNKNOWN",
            "status": result.decision,
            "morph_score": result.confidence,
            "tamper_result": findings.get("tamper", {}),
            "signature_result": findings.get("signature", {}),
            "fusion_result": findings.get("fusion", {}),
        })
        
        return result
