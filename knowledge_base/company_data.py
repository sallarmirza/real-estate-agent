"""NourDoc source-backed knowledge, organized into retrievable topic records."""

from typing import Dict, List

from langchain_core.documents import Document


CATEGORIZED_INFO: Dict[str, List[str]] = {
    "Brand and Company": [
        "NourDoc is an ambient clinical intelligence platform for modern healthcare.",
        "NourDoc transforms clinical conversations into structured healthcare information to support clinical documentation, coding assistance and downstream workflows.",
        "NourDoc's stated purpose is to help healthcare professionals spend more time listening, thinking and caring, and less time documenting.",
        "NourDoc's tagline is: Listen to the Patient. Let AI Handle the Paperwork.",
        "NourDoc is developed by M3 Hive, an AI and technology company.",
        "The stated international collaboration is Canadian ownership and global positioning, Pakistani engineering through M3 Hive, and Finnish research and healthcare perspectives.",
        "NourDoc describes its foundation as Canadian leadership, Finnish clinical research and Pakistani engineering.",
        "The site describes global collaboration across Canada, Finland and Pakistan.",
        "NourDoc's stated mission is to reduce administrative friction, improve access to clinical information and help healthcare professionals focus on patient care.",
        "NourDoc's stated vision expands from conversation to documentation, coding, integration, intelligence and action.",
        "NourDoc describes itself as a global healthcare AI initiative, developed by M3 Hive with international healthcare, research and commercial perspectives.",
        "M3 Hive's stated expertise includes artificial intelligence, machine learning, data engineering, software development, cloud platforms, generative AI and intelligent automation.",
        "The website footer says: Canadian Ownership • Pakistani Engineering • Finnish Research. Built by M3 Hive.",
        "NourDoc's public site is https://nour-doc.com/.",
    ],
    "Product and Core Capabilities": [
        "NourDoc combines AI-assisted speech processing, clinical language understanding, structured documentation, coding assistance and healthcare-system integration.",
        "Ambient clinical capture is intended to capture natural doctor-patient conversations without requiring clinicians to interrupt their consultation workflow.",
        "AI transcription converts spoken clinical conversations into text.",
        "Clinical language processing identifies and organizes clinically relevant information from conversations and notes.",
        "NourDoc can draft structured SOAP documentation: Subjective, Objective, Assessment and Plan.",
        "NourDoc supports ICD-10-oriented diagnosis documentation and coding workflows; this is assistance, not a guarantee of correct coding.",
        "NourDoc supports CPT-oriented procedure and service documentation workflows; this is assistance, not a guarantee of correct coding.",
        "Clinicians can review, edit and validate AI-generated documentation before finalization.",
        "Processed information can be made available in multiple structured output formats for downstream processing.",
        "The platform's described capabilities include speech-to-documentation, clinical structuring, coding assistance and workflow integration.",
        "NourDoc says it works with clinical conversations, recorded voice, existing clinical notes, transcripts and structured clinical data.",
        "The product site describes the ambient clinical intelligence suite as designed for individual practitioners and healthcare networks.",
        "The product page presents ambient clinical capture and numbered core modules for AI transcription, clinical language processing, SOAP documentation, ICD-10 assistance, CPT assistance, clinician review and structured output. Its supplied page text shows module numbering through Core Module 08 but does not clearly provide a separate description for every numbered module.",
        "The homepage's conversation-to-intelligence flow lists clinical conversation capture, AI transcription and clinical understanding, structured clinical documentation, ICD-10/CPT assistance, multiple output formats, and EHR/EMR/HIMS, coding and billing workflows.",
    ],
    "Clinical Workflow and Architecture": [
        "NourDoc describes an end-to-end pipeline: clinical dialogue and ambient acoustic capture; acoustic processing; contextual clinical understanding; SOAP note synthesis; ICD-10 and CPT mapping; and EHR dispatch.",
        "The stated ambient capture architecture capabilities include multichannel input, noise cancellation and doctor-patient voice separation.",
        "The product describes a human-in-the-loop clinical verification workflow.",
        "The stated workflow transforms natural spoken consultations into structured SOAP notes, then makes reviewed information available to downstream workflows.",
        "The site describes an AI transcription and clinical-understanding step that converts speech and extracts medical-entity relationships.",
        "The NourDoc app workflow is: record a consultation, let NourDoc process the conversation, review generated documentation and continue with the clinical workflow.",
        "The Android point-of-care assistant is described as Android v1.0; the site says Google Play is available.",
        "The example SOAP sections shown on the site are Subjective and Chief Complaint, Objective Examination, Clinical Assessment, and Care and Treatment Plan.",
        "The system is described as assistive: qualified professionals review, validate and finalize information according to their organization's workflow and applicable requirements.",
        "NourDoc states that it does not aim to replace clinical judgment; its objective is to give clinical judgment more time and better-organized information.",
        "An example clinical display on the site shows an acute bronchitis assessment and ICD-10 J20.9 / CPT 99214 as illustrative coding support, not as patient-specific medical advice.",
    ],
    "Outputs, Integration and Deployment": [
        "The website lists JSON, XML, CSV, PDF and API or integration payloads as possible output formats, subject to the workflow and configuration.",
        "NourDoc is positioned to connect with EHR (Electronic Health Record), EMR (Electronic Medical Record) and HIMS (Hospital Information Management System) environments.",
        "The site also identifies coding, billing, telemedicine, analytics, data platforms and internal applications as potential downstream systems.",
        "NourDoc says integrations can be designed around the technical architecture and capabilities of the target system; this does not establish that a specific integration is already live.",
        "The site describes point-of-care flow from patient or encounter data through NourDoc, documentation and coding information into EHR, EMR or HIMS.",
        "The site describes enterprise batch flow from existing clinical records through NourDoc batch processing to structured output and coding, billing or claims workflows.",
        "The platform describes API integration, batch workflows, multiple output formats and enterprise user management as architecture capabilities.",
        "NourDoc describes cloud-native deployment for centrally managed, scalable healthcare AI infrastructure.",
        "On-premises deployment may be configured within an organization's own infrastructure where required by data-residency, governance or infrastructure requirements.",
        "Hybrid deployment is described as combining secure cloud compute or services with existing on-premises environments.",
        "Specific integration availability, implementation scope, deployment configuration and target-system compatibility require technical confirmation.",
        "The site says NourDoc is not intended to operate as an isolated documentation application, but as a clinical intelligence layer for existing systems.",
    ],
    "Scale and Enterprise Processing": [
        "NourDoc states that its platform architecture is designed to handle 1+ million clinical encounters per day in appropriately configured enterprise environments.",
        "The 1+ million encounters-per-day figure is presented as architectural capacity, not a measured service-level guarantee; environment and configuration matter.",
        "The website describes point-of-care documentation as one clinician, one consultation and one SOAP note, and enterprise batch processing as thousands to millions of encounters.",
        "Enterprise batch processing is described for large volumes of voice recordings, clinical notes, consultation transcripts, medical documentation and digital records.",
        "The described six-stage batch pipeline is input; AI processing; structured documentation; coding support; output; and downstream workflow.",
        "The batch input examples include voice, clinical notes, transcripts and existing documentation.",
        "The AI-processing examples include speech-to-text, clinical language processing and clinical structuring.",
        "The documentation examples include SOAP notes, clinical summaries and structured clinical information.",
        "The coding-support examples include ICD-10, CPT, clinical terminology and coding-oriented information.",
        "The output examples include structured data, documents, APIs, integration payloads and organization-specific formats.",
        "The downstream workflow examples include medical coding, billing, claims preparation, clearance and EHR, EMR or HIMS workflows.",
        "NourDoc describes batch processing for coding, billing and revenue-cycle workflows, with professional review and validation according to organizational procedures.",
    ],
    "Clinical Benefits and Use Cases": [
        "NourDoc is intended to reduce repetitive note-taking and post-consultation documentation effort.",
        "The site describes clinicians reviewing, editing and approving AI-generated structured notes instead of typing from scratch.",
        "The stated clinician benefits include spending less time typing, staying focused on the patient, and reviewing rather than reconstructing notes.",
        "Practice benefits described include standardized documentation, operational efficiency and supporting growing consultation volumes.",
        "Hospital and network capabilities described include high-volume documentation, EHR/EMR/HIMS integration and flexible deployment.",
        "Coding and billing use cases include processing clinical information at scale, structured coding support and downstream-ready outputs.",
        "The site describes patient-facing goals of more eye contact, less screen time, calmer consultations and better human connection; these are intended benefits, not guaranteed outcomes.",
        "The Why NourDoc page contrasts a traditional workflow it describes as 2+ hours of screen time with a NourDoc section headed '100% Patient Connection'. These are website marketing statements, not independently substantiated outcome measurements.",
        "The Why NourDoc page describes repetitive typing, screen switching, after-hours note reconstruction, manual ICD-10/CPT lookup, administrative fatigue and manual movement between billing systems as workflow frictions NourDoc aims to address.",
        "The benefits page depicts multi-clinician capture, uniform SOAP structuring and EHR/billing export as a practice workflow; specific support and integration scope still require product and technical confirmation.",
        "The example in the Benefits page shows an illustrative live ambient session, clinical synthesis marked ready, a sample assessment, ICD-10/CPT coding support and a physician-in-control label. It is not a real patient record or a promise of clinical correctness.",
        "NourDoc describes structured clinical information as potentially supporting documentation, coding and billing preparation, EHR/EMR/HIMS workflows, analytics and clinical intelligence.",
        "The site describes clinical information dimensions such as symptoms, history, findings, assessment, treatment plans, diagnoses, procedures, clinical terminology and coding information.",
        "NourDoc can support clinical documentation, medical coding, billing preparation, clinical data processing, record management, system workflows and batch processing.",
    ],
    "Security, Privacy and Responsible AI": [
        "NourDoc says security, privacy, access control, governance and responsible AI principles are central to its development.",
        "The security pillars described are controlled access, data governance, secure processing and auditability.",
        "The site says supported deployments can be configured around authentication and authorization, organizational data-handling and retention policies, controlled processing, monitoring and audit requirements.",
        "The conceptual governance flow shown is authentication, secure processing, human review, then governed records or structured export.",
        "The site describes cloud infrastructure as supporting scalability, centralized management, integration and enterprise workloads, including high-volume processing.",
        "The website says on-premises deployment can be configured for organizations with requirements relating to infrastructure ownership, data residency, internal governance, network architecture and deployment control.",
        "AI-generated documentation and coding-related outputs should be reviewed and validated according to organizational policies and applicable professional requirements.",
        "Healthcare privacy, security and compliance requirements differ by country, organization and deployment model; NourDoc says the appropriate technical, contractual and governance configuration is determined with each organization.",
        "The subscription page claims TLS 1.3 protection for audio transmission and AES-256 protection for stored documentation artifacts. Treat these as NourDoc's published claims; verify implementation and contractual scope with NourDoc.",
        "The subscription page says strict tenant isolation is used to prevent cross-practice data leakage. Treat this as a published claim requiring security and contractual confirmation.",
        "The subscription page says clinical notes and patient interactions are not sold, brokered or used for open foundation-model training without explicit consent, and that audio is processed for the encounter under documented retention policies. Confirm current contractual terms directly.",
        "The website says security and compliance are part of the deployment conversation; it does not name a specific certification or claim universal regulatory compliance.",
        "The phrase 'Full Regulatory & Organizational Compliance' appears as a heading, but the site also says requirements vary and must be configured for the operating environment; do not claim a particular certification or blanket compliance status.",
        "Clinicians retain final professional responsibility to review and verify generated notes before chart sign-off; NourDoc does not claim automated clinical decision outcomes.",
    ],
    "Pricing Regions and Disclosures": [
        "NourDoc's pricing page offers Pakistan PKR billing and International USD billing catalogues; actual available currency and payment method depend on account region and payment setup.",
        "The pricing page labels the active catalogue as Pakistan B2C and Institutional (PKR).",
        "The pricing page states reference prepaid-pack pricing of PKR 19.39 per minute. It explicitly says recurring monthly fees, overage rates and annual billing terms require official product-owner approval before launch.",
        "The pricing page says taxes are calculated at checkout where applicable.",
        "The pricing page says it does not fabricate arbitrary foreign-exchange conversions; international rates and regional currencies must be confirmed from the applicable catalogue.",
        "The Starter, Growth and Professional monthly prices shown are marked as reference values or pending commercial approval, not confirmed final recurring charges.",
        "The Free Trial is displayed at PKR 0 with a proposed 30-minute allowance; the page says the proposed trial allowance requires approval.",
        "The Extended Trial is shown as 100 minutes for USD 9, with local Pakistan pricing, taxes and payment handling subject to confirmation.",
        "Do not represent any reference price, proposed allowance, pending overage or unapproved plan term as a confirmed live offer. Direct the user to NourDoc for current approved commercial terms.",
    ],
    "Subscription Plans": [
        "Free Trial: the pricing page shows 30 processing minutes at PKR 0, no card required, and 30-day evaluation validity; the allowance is explicitly described as proposed and subject to approval.",
        "Free Trial inclusions shown are ambient clinical speech transcription, structured SOAP note generation, clinical visit summaries, Android app access, and copy/export to clipboard or PDF.",
        "Free Trial overage rule shown is a hard stop at the limit, with no overage; confirm the proposed trial allowance and current product terms.",
        "Starter: 300 included minutes per month; a displayed reference price is PKR 5,817/month, derived from the reference prepaid-pack rate and explicitly subject to commercial approval.",
        "Starter inclusions shown are standard ambient transcription, SOAP notes, encounter summaries, a basic usage dashboard, and standard email/helpdesk support; overage terms require commercial confirmation and minutes do not roll over.",
        "Growth: 1,500 included minutes per month; a displayed reference price is PKR 29,085/month and the page says the recurring fee is subject to final approval.",
        "Growth inclusions shown are high-accuracy multi-accent transcription, advanced SOAP notes and summaries, ICD-10 suggestions subject to verification, standard usage metering, possible multi-clinician management subject to approval, and standard clinical support.",
        "Professional: 5,000 included minutes per month; a displayed reference price is PKR 96,950/month and monthly subscription terms are pending commercial sign-off.",
        "Professional inclusions shown are a priority processing queue, SOAP and ICD-10 suggestions with CPT workflow options, practice-wide team/admin controls, usage analytics, audit logging and priority clinician support; validate current entitlements and commercial approval.",
        "Enterprise: custom quotation, with capacity commitments shown from 50,000 to 1,000,000+ minutes per month; custom SLA and contract apply.",
        "Enterprise inclusions shown are custom EHR/EMR/HIMS integration pipelines, central administration and role-based access, dedicated cloud/hybrid/on-premises deployment, contractual SLA, technical account management, batch processing and custom data retention.",
        "Enterprise proposal response is described as scoped within one business day; confirm current response commitments with NourDoc.",
        "The separate enterprise capacity cards show Silver at 50,000 minutes/month, Gold at 250,000 minutes/month and Enterprise 1M+ at 1,000,000+ minutes/month, all custom quotation.",
        "The pricing page says included minutes start at the beginning of each billing cycle and reset at the next cycle. Starter, Growth and Professional are shown with no rollover.",
        "Enterprise rollover is governed by the contractual commitment schedule; overage is at the contractually agreed rate.",
        "The pricing page says usage alerts are intended at 70%, 90% and 100% of capacity; overages require explicit approval or documented plan settings, with no silent billing.",
        "The billable-minute description says billing starts when ambient recording is processed into clinical synthesis and stops on job completion; pauses between discussions are not billed. Confirm live metering behavior and current terms.",
        "Failed encounters caused by network interruptions or system timeouts are stated to be excluded from billable-minute totals.",
        "The page says clinicians can upgrade or add approved top-up capacity; current top-up availability and pricing require commercial confirmation.",
    ],
    "Trials, Entitlements and Payments": [
        "The site presents a no-card Free Trial and a zero-charge guarantee; processing is said to pause after the trial allowance until an active plan or extended trial is selected. The trial allowance itself is marked proposed and requires approval.",
        "The Extended Trial is presented as a one-time 100-minute package for USD 9, subject to local taxes, gateway confirmation and Pakistan-equivalent pricing confirmation; it is not described as an involuntary auto-renewal.",
        "ICD-10 suggestions and CPT procedural alignments are described as advanced capabilities on Growth, Professional and Enterprise subject to regional entitlement activation.",
        "The pricing page's comparison matrix marks some ICD-10, CPT, team, integration and deployment entitlements as Confirm, Pending, Optional or subject to approval/configuration. Do not promise a pending or optional entitlement without confirmation.",
        "The site says capabilities marked with an asterisk depend on current product capability, configuration, support model and formal commercial approval; unavailable or unconfigured features should not be represented as active benefits.",
        "The accepted-payment section shows Visa/Mastercard cards as Live Enabled, and JazzCash and EasyPaisa as Subject to Activation.",
        "The payment page shows direct bank transfer/IBFT for institutional invoicing as Live Enabled.",
        "The site says financial transactions are tokenized and processed through certified regional banking partners; confirm current payment availability in the user's region.",
        "Pakistan users are described as billed in PKR through locally supported payment gateways; international users are described as billed in USD or regional currency via international payment methods, subject to catalogue and payment availability.",
    ],
    "Pricing Estimator and Plan Comparison": [
        "The volume estimator calculates monthly processing minutes from average consultations per day, average processing duration per encounter, number of clinicians and working days per month.",
        "The estimator example uses one solo clinician, 20 consultations per day, 8 minutes per encounter and 26 working days, yielding 4,160 minutes per month, 520 encounters and 2.7 hours of daily processing time.",
        "The estimator example recommends Professional for 4,160 estimated minutes against the displayed 5,000-minute capacity, but says estimated monthly charge requires commercial confirmation.",
        "The subscription comparison matrix lists AI transcription, SOAP note generation, visit summaries, ICD-10 suggestions, CPT suggestions, usage dashboard, team management, central administration, integrations, dedicated deployment and SLA/support as comparison capabilities.",
        "The comparison matrix marks some plan benefits as Limited, Confirm, Pending, Optional or Contractual. These labels mean entitlements are not universally confirmed; check the current plan catalogue.",
        "Integrations named in the comparison matrix include HL7, FHIR, REST API and native EMR/EHR/HIMS pipeline integration, but are marked optional or custom depending on tier and require technical confirmation.",
    ],
    "Sales, Contact and Support": [
        "NourDoc sales email: hello@nour-doc.com.",
        "NourDoc support email: support@nour-doc.com.",
        "The contact page offers support, sales, product demonstration and partnership contact routes.",
        "The sales form asks for first name, last name, company name, work email and country; contact number is optional and the user may optionally describe what to cover.",
        "The contact-sales form lists Canada, United States, Pakistan, Finland and Other as country choices.",
        "The sales page says the team will reply by email shortly and offers a focused conversation about the user's workflow, NourDoc options and next steps.",
        "The support hub links to platform information, plans and billing, security and compliance, and contact support.",
        "The site invites organizations to request a technical demo, enterprise proposal, integration discussion or partnership conversation.",
        "The site lists Vancouver, Canada as NourDoc headquarters: 450 West Hastings Street, Vancouver, BC V6B 1L1, Canada.",
        "The contact page also lists an Iceland office at Eskihlid, Reykjavik 105, Iceland.",
        "The contact page also lists an Oman office at Al-Azaibah, Muscat, Oman.",
        "The contact page also lists a South Africa office at 11 Langeberg Rd, Eversdal, 7550, Cape Town, South Africa.",
        "The About page describes Finnish research and healthcare perspectives, but the contact page lists an Iceland office rather than a Finland office. Do not conflate these locations; ask NourDoc to clarify if needed.",
        "The website's global-collaboration summary names Canada, Finland and Pakistan, while the contact page lists offices in Canada, Iceland, Oman and South Africa. Treat these as distinct published statements, not a definitive complete office list.",
        "The website navigation includes About NourDoc, Partners & Collaborators, Pricing, Product, Why NourDoc and Contact.",
    ],
    "Partnerships and Research": [
        "NourDoc invites collaboration with clinicians, researchers, healthcare institutions and technology providers worldwide.",
        "The partnership page describes six collaboration tracks: clinical collaboration, research collaboration, technology integration, commercial partnership, enterprise deployment, and coding/billing partnership.",
        "Clinical collaboration is described as evaluating NourDoc in real-world clinical environments.",
        "Research collaboration is described around ambient clinical intelligence, documentation and healthcare AI.",
        "Technology integration collaboration is described as connecting NourDoc with healthcare systems and platforms.",
        "Commercial partnership is described as bringing NourDoc into new healthcare markets.",
        "Enterprise deployment collaboration is described for hospitals, healthcare networks and organizations.",
        "Coding and billing partnership is described for using batch-processing capabilities in medical coding, billing and revenue-cycle workflows.",
        "The additional partnership tracks mention algorithmic precision, clinical validation, ambient-intelligence studies, point-of-care workflow testing, physician documentation experience, EHR/EMR integration, API data feeds, batch pipelines, enterprise deployment, regional distribution and revenue-cycle partnerships.",
        "The site says clinical validation and real-world clinical insight contribute to product evolution; it does not publish specific study results or validation statistics in the supplied content.",
    ],
    "Published FAQs": [
        "The pricing FAQ topics include billable processing minutes, trial eligibility, monthly minute resets, overages, rollover, cancellation and refunds, mid-cycle plan changes, multi-clinician accounts, ICD-10/CPT availability, international billing, and privacy/security.",
        "The supplied FAQ answer says free trial processing is 30 minutes and no card is required, while elsewhere the allowance is described as proposed and subject to approval. Present it as a published proposal, not a guaranteed live entitlement.",
        "The supplied FAQ says monthly minute allowances are 300 for Starter, 1,500 for Growth and 5,000 for Professional, with custom Enterprise capacity from 50,000 to 1,000,000+ minutes; minutes reset at the beginning of each billing cycle.",
        "The supplied FAQ says Pakistan accounts use PKR and local payment gateways, while international accounts use USD or regional currency through international payment methods; do not invent conversion rates.",
        "The supplied FAQ's security answer claims TLS 1.3 in transit and AES-256 at rest, says audio is processed by a secure AI engine, and says patient data is not sold or used for public AI training without explicit consent. Treat these as published claims and direct users to current contractual/security documentation.",
        "The supplied pricing page does not specify a definitive cancellation or refund policy, nor confirm every plan-change or overage detail. For these questions, say the supplied information does not confirm the policy and refer the user to support@nour-doc.com.",
    ],
}


def get_company_documents() -> List[Document]:
    """Return all NourDoc facts as documents with stable source metadata."""
    documents = []
    for category, entries in CATEGORIZED_INFO.items():
        for index, entry in enumerate(entries):
            documents.append(
                Document(
                    page_content=entry,
                    metadata={
                        "source": "nourdoc_website_content",
                        "category": category,
                        "index": index,
                    },
                )
            )
    return documents



from typing import Dict, List
from collections import defaultdict
from langchain_core.documents import Document


def build_category_index() -> Dict[str, List[Document]]:
    """Build category-indexed documents once."""
    index = defaultdict(list)

    for category, entries in CATEGORIZED_INFO.items():
        for i, entry in enumerate(entries):
            index[category.casefold()].append(
                Document(
                    page_content=entry,
                    metadata={
                        "source": "nourdoc_website_content",
                        "category": category,
                        "index": i,
                    },
                )
            )

    return dict(index)


# Build once at application startup
CATEGORY_INDEX = build_category_index()


def get_category_documents(category: str) -> List[Document]:
    """Retrieve category documents efficiently."""
    if not category:
        return []

    return CATEGORY_INDEX.get(category.strip().casefold(), [])
