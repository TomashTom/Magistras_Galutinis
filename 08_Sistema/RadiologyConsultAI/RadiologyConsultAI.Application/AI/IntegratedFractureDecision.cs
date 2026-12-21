namespace RadiologyConsultAI.Application.AI;

public static class IntegratedFractureDecision
{
    public static bool? Calculate(
        bool? denseNet,
        bool? fasterRcnn)
    {
        // Pakanka vieno teigiamo sprendimo.
        if (denseNet == true || fasterRcnn == true)
        {
            return true;
        }

        // Neigiamas rezultatas tik kai abu neigiami.
        if (denseNet == false && fasterRcnn == false)
        {
            return false;
        }

        // Vieno arba abieju modeliu rezultatu nepakanka.
        return null;
    }
}
