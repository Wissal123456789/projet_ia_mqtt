#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

int main()
{
    FILE *file = fopen("fake_engine_dataset.txt", "r");

    if (!file)
    {
        printf("Erreur ouverture fichier\n");
        return 1;
    }

    char line[2048];
    int last_unit = -1;

    while (fgets(line, sizeof(line), file))
    {
        float v[26];
        int i = 0;

        char *token = strtok(line, " \t\n");
        while (token != NULL && i < 26)
        {
            v[i++] = atof(token);
            token = strtok(NULL, " \t\n");
        }

        if (i < 26)
            continue;

        // =========================
        // 🎯 UNIT + CAPTEURS
        // =========================
        int unit = (int)v[0];
        int cycle = (int)v[1];

        float s2 = v[6];
        float s3 = v[7];
        float s4 = v[8];
        float s7 = v[11];
        float s11 = v[15];
        float s12 = v[16];
        float s15 = v[19];
        float s20 = v[24];
        float s21 = v[25];

        if (unit != last_unit)
        {
            printf("\n>>> Moteur #%d démarré (cycle %d)\n", unit, cycle);
            last_unit = unit;
        }

        char command[1024];

        // =========================
        // 📡 MQTT JSON — avec unit
        // =========================
        sprintf(command,
                "C:\\Progra~1\\mosquitto\\mosquitto_pub.exe -h localhost -t sensors/data -m "
                "\"{\\\"unit\\\":%d,\\\"cycle\\\":%d,"
                "\\\"s2\\\":%.5f,\\\"s3\\\":%.5f,\\\"s4\\\":%.5f,\\\"s7\\\":%.5f,"
                "\\\"s11\\\":%.5f,\\\"s12\\\":%.5f,\\\"s15\\\":%.5f,"
                "\\\"s20\\\":%.5f,\\\"s21\\\":%.5f}\"",
                unit, cycle,
                s2, s3, s4, s7, s11, s12, s15, s20, s21);

        int result = system(command);

        if (result != 0)
            printf("Erreur MQTT (unit=%d cycle=%d)\n", unit, cycle);
        else
            printf("Envoye — Unit:%d  Cycle:%d\n", unit, cycle);

        Sleep(1000);
    }

    fclose(file);
    return 0;
}