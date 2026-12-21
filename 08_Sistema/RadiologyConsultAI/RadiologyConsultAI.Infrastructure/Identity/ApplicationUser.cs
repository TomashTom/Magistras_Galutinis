using Microsoft.AspNetCore.Identity;

namespace RadiologyConsultAI.Infrastructure.Identity;

public class ApplicationUser : IdentityUser
{
    // Identity jau saugo el. paštą, slaptažodį ir kitus prisijungimo duomenis.
    // Čia laikome tik papildomą informaciją, kurios reikia mūsų sistemai.

    public string FirstName { get; set; } = string.Empty;

    public string LastName { get; set; } = string.Empty;

    public bool IsActive { get; set; } = true;
}
