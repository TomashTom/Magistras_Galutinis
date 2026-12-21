using RadiologyConsultAI.Domain.Enums;

namespace RadiologyConsultAI.Domain.Entities;

public class MedicalCase
{
    public int Id { get; set; }

    // Prototipe nenaudojame paciento vardo ar asmens kodo
    // Senasis kodas paliekamas suderinamumui.
    public string PatientCode { get; set; } = string.Empty;

    // Nullable, kad esami atvejai liktu galioti.
    public int? PatientId { get; set; }

    public Patient? Patient { get; set; }

    public string Title { get; set; } = string.Empty;

    public string? Description { get; set; }

    public StudyType StudyType { get; set; } = StudyType.XRay;

    public CaseStatus Status { get; set; } = CaseStatus.Draft;

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public DateTime? UpdatedAt { get; set; }


    // =====================================================
    // USER
    // =====================================================

    public string CreatedByUserId { get; set; } = string.Empty;


    // =====================================================
    // MEDICAL IMAGES
    // =====================================================

    public ICollection<MedicalImage> Images { get; set; }
        = new List<MedicalImage>();


    // =====================================================
    // INITIAL DOCTOR OPINION
    // =====================================================

    public DoctorOpinion? InitialOpinion { get; set; }


    // =====================================================
    // AI ANALYSES
    // =====================================================

    public ICollection<AIAnalysis> AIAnalyses { get; set; }
        = new List<AIAnalysis>();


    // =====================================================
    // CONSULTATIONS
    // =====================================================

    public ICollection<MedicalConsultation> Consultations { get; set; }
        = new List<MedicalConsultation>();


    // =====================================================
    // FINAL REPORT
    // =====================================================

    public FinalReport? FinalReport { get; set; }
    public ICollection<CaseAuditEvent> AuditEvents { get; set; }
    = new List<CaseAuditEvent>();
}