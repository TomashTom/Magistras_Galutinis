using System.ComponentModel.DataAnnotations;

namespace RadiologyConsultAI.Domain.Entities
{
    public class MedicalConsultation
    {
        public int Id { get; set; }


        // =====================================================
        // MEDICAL CASE
        // =====================================================

        [Required]
        public int MedicalCaseId { get; set; }

        public MedicalCase MedicalCase { get; set; } = null!;


        // =====================================================
        // CONSULTATION REQUEST
        // =====================================================

        [Required]
        [MaxLength(150)]
        public string RequestedByName { get; set; } = string.Empty;


        [MaxLength(150)]
        public string? ConsultantName { get; set; }


        [MaxLength(150)]
        public string? ConsultantSpecialty { get; set; }


        [Required]
        [MaxLength(3000)]
        public string Question { get; set; } = string.Empty;


        // =====================================================
        // CONSULTANT RESPONSE
        // =====================================================

        [MaxLength(5000)]
        public string? Response { get; set; }


        [MaxLength(3000)]
        public string? Recommendation { get; set; }


        // =====================================================
        // STATUS
        // =====================================================

        [Required]
        [MaxLength(50)]
        public string Status { get; set; } = "Pending";


        // =====================================================
        // DATES
        // =====================================================

        public DateTime RequestedAt { get; set; } = DateTime.UtcNow;

        public DateTime? RespondedAt { get; set; }

        public DateTime? CompletedAt { get; set; }
    }
}