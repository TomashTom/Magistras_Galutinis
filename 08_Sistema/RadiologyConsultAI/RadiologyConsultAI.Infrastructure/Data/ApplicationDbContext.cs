using Microsoft.AspNetCore.Identity.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore;
using RadiologyConsultAI.Domain.Entities;
using RadiologyConsultAI.Infrastructure.Identity;

namespace RadiologyConsultAI.Infrastructure.Data;

public class ApplicationDbContext : IdentityDbContext<ApplicationUser>
{
    public ApplicationDbContext(DbContextOptions<ApplicationDbContext> options)
        : base(options)
    {
    }

    // =====================================================
    // TABLES
    // =====================================================

    public DbSet<Specialty> Specialties => Set<Specialty>();

    public DbSet<DoctorProfile> DoctorProfiles => Set<DoctorProfile>();

    public DbSet<Patient> Patients => Set<Patient>();

    public DbSet<MedicalCase> MedicalCases => Set<MedicalCase>();

    public DbSet<MedicalImage> MedicalImages => Set<MedicalImage>();

    public DbSet<DoctorOpinion> DoctorOpinions => Set<DoctorOpinion>();

    public DbSet<AIAnalysis> AIAnalyses => Set<AIAnalysis>();

    public DbSet<AIAnalysisArtifact> AIAnalysisArtifacts => Set<AIAnalysisArtifact>();

    public DbSet<MedicalConsultation> MedicalConsultations => Set<MedicalConsultation>();
    public DbSet<FinalReport> FinalReports => Set<FinalReport>();
    public DbSet<CaseAuditEvent> CaseAuditEvents
    => Set<CaseAuditEvent>();


    protected override void OnModelCreating(ModelBuilder builder)
    {
        base.OnModelCreating(builder);


        // =====================================================
        // DOCTOR PROFILE / SPECIALTY
        // =====================================================

        // Viena specialybė gali turėti daug gydytojų
        builder.Entity<DoctorProfile>()
            .HasOne(d => d.Specialty)
            .WithMany(s => s.Doctors)
            .HasForeignKey(d => d.SpecialtyId)
            .OnDelete(DeleteBehavior.Restrict);


        // Vienam prisijungimo naudotojui priskiriamas vienas gydytojo profilis
        builder.Entity<DoctorProfile>()
            .HasIndex(d => d.UserId)
            .IsUnique();


        // =====================================================
        // =====================================================
        // PATIENT
        // =====================================================

        // Paciento kodas turi buti unikalus.
        builder.Entity<Patient>()
            .HasIndex(p => p.PatientCode)
            .IsUnique();

        builder.Entity<Patient>()
            .Property(p => p.PatientCode)
            .HasMaxLength(50)
            .IsRequired();

        // Vienas pacientas gali tureti daug atveju.
        builder.Entity<MedicalCase>()
            .HasOne(c => c.Patient)
            .WithMany(p => p.MedicalCases)
            .HasForeignKey(c => c.PatientId)
            .OnDelete(DeleteBehavior.Restrict);

        // =====================================================
        // MEDICAL IMAGE
        // =====================================================

        builder.Entity<MedicalImage>()
            .HasOne(i => i.MedicalCase)
            .WithMany(c => c.Images)
            .HasForeignKey(i => i.MedicalCaseId)
            .OnDelete(DeleteBehavior.Cascade);


        // =====================================================
        // DOCTOR OPINION
        // =====================================================

        builder.Entity<DoctorOpinion>()
            .HasOne(o => o.MedicalCase)
            .WithOne(c => c.InitialOpinion)
            .HasForeignKey<DoctorOpinion>(o => o.MedicalCaseId)
            .OnDelete(DeleteBehavior.Cascade);


        // =====================================================
        // AI ANALYSIS
        // =====================================================

        builder.Entity<AIAnalysis>()
            .HasOne(a => a.MedicalCase)
            .WithMany(c => c.AIAnalyses)
            .HasForeignKey(a => a.MedicalCaseId)
            .OnDelete(DeleteBehavior.Cascade);


        builder.Entity<AIAnalysis>()
            .HasOne(a => a.MedicalImage)
            .WithMany(i => i.AIAnalyses)
            .HasForeignKey(a => a.MedicalImageId)
            .OnDelete(DeleteBehavior.Restrict);


        // =====================================================
        // AI ANALYSIS ARTIFACTS
        // =====================================================

        builder.Entity<AIAnalysisArtifact>()
            .HasOne(a => a.AIAnalysis)
            .WithMany(a => a.Artifacts)
            .HasForeignKey(a => a.AIAnalysisId)
            .OnDelete(DeleteBehavior.Cascade);


        // =====================================================
        // MEDICAL CONSULTATIONS
        // =====================================================

        // Vienas medicininis atvejis gali turėti daug konsultacijų
        builder.Entity<MedicalConsultation>()
            .HasOne(c => c.MedicalCase)
            .WithMany(c => c.Consultations)
            .HasForeignKey(c => c.MedicalCaseId)
            .OnDelete(DeleteBehavior.Cascade);

        builder.Entity<FinalReport>()
            .HasOne(r => r.MedicalCase)
            .WithOne(c => c.FinalReport)
            .HasForeignKey<FinalReport>(r => r.MedicalCaseId)
            .OnDelete(DeleteBehavior.Cascade);

        builder.Entity<CaseAuditEvent>()
            .HasOne(e => e.MedicalCase)
            .WithMany(c => c.AuditEvents)
            .HasForeignKey(e => e.MedicalCaseId)
            .OnDelete(DeleteBehavior.Cascade);
    }
}