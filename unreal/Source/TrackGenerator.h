// Procedural race track for CARLA.
// Builds, from one spline (circle or centreline CSV):
//   asphalt road, red/white kerbs on both edges, white edge lines,
//   dashed centre line, chequered start/finish line, direction chevrons,
//   and a wall on both sides.
// Everything is generated in OnConstruction, so changing a setting in the
// Details panel rebuilds the track immediately.
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "TrackGenerator.generated.h"

class USplineComponent;
class UStaticMesh;
class UMaterialInterface;

UCLASS()
class CARLAUE4_API ATrackGenerator : public AActor
{
  GENERATED_BODY()

public:
  ATrackGenerator();

  virtual void OnConstruction(const FTransform &Transform) override;

  UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Track")
  USplineComponent *TrackSpline;

  // ---------------------------------------------------------------- shape

  /** If true, the spline is regenerated as a circle. Turn off to use the CSV or hand-edited points. */
  UPROPERTY(EditAnywhere, Category = "Track|Shape")
  bool bBuildCircle = true;

  /** Circle radius in cm (15000 = 150 m). */
  UPROPERTY(EditAnywhere, Category = "Track|Shape", meta = (EditCondition = "bBuildCircle", ClampMin = "500"))
  float Radius = 15000.f;

  UPROPERTY(EditAnywhere, Category = "Track|Shape", meta = (EditCondition = "bBuildCircle", ClampMin = "3"))
  int32 NumPoints = 30;

  /** Centreline CSV (columns x_m,y_m; header line allowed), used when Build Circle is off.
      Absolute path, or relative to the project folder. Values are CARLA/UE metres. */
  UPROPERTY(EditAnywhere, Category = "Track|Shape", meta = (EditCondition = "!bBuildCircle", FilePathFilter = "csv"))
  FFilePath CenterlineCsv;

  /** Use every Nth CSV row as a spline point (CSV is 2 m spaced, so 5 = one point every 10 m). */
  UPROPERTY(EditAnywhere, Category = "Track|Shape", meta = (EditCondition = "!bBuildCircle", ClampMin = "1"))
  int32 CsvPointStep = 5;

  UPROPERTY(EditAnywhere, Category = "Track|Shape")
  bool bClosedLoop = true;

  /** Road width in metres (asphalt only, kerbs are outside it). */
  UPROPERTY(EditAnywhere, Category = "Track|Shape", meta = (ClampMin = "1"))
  float RoadWidth = 12.f;

  // ---------------------------------------------------------------- look

  /** 100x100x100 cm block mesh with complex collision, e.g. SM_TrackBlock. */
  UPROPERTY(EditAnywhere, Category = "Track|Look")
  UStaticMesh *BlockMesh = nullptr;

  /** Material with a Vector Parameter named "Color" (e.g. M_TrackColor). Used to colour road,
      kerbs, lines and walls. If empty, the explicit materials below are used instead. */
  UPROPERTY(EditAnywhere, Category = "Track|Look")
  UMaterialInterface *ColorMaterial = nullptr;

  UPROPERTY(EditAnywhere, Category = "Track|Look")
  FLinearColor AsphaltColor = FLinearColor(0.018f, 0.018f, 0.022f);

  UPROPERTY(EditAnywhere, Category = "Track|Look")
  FLinearColor KerbRedColor = FLinearColor(0.75f, 0.01f, 0.01f);

  UPROPERTY(EditAnywhere, Category = "Track|Look")
  FLinearColor WhiteColor = FLinearColor(0.85f, 0.85f, 0.85f);

  UPROPERTY(EditAnywhere, Category = "Track|Look")
  FLinearColor BlackColor = FLinearColor(0.01f, 0.01f, 0.01f);

  /** Optional: overrides the asphalt colour with a real material. */
  UPROPERTY(EditAnywhere, Category = "Track|Look")
  UMaterialInterface *RoadMaterial = nullptr;

  // ---------------------------------------------------------------- kerbs

  UPROPERTY(EditAnywhere, Category = "Track|Kerbs")
  bool bBuildKerbs = true;

  /** Kerb width in metres (each side). */
  UPROPERTY(EditAnywhere, Category = "Track|Kerbs", meta = (ClampMin = "0.2"))
  float KerbWidth = 1.0f;

  /** Length of one red or white stripe in metres. */
  UPROPERTY(EditAnywhere, Category = "Track|Kerbs", meta = (ClampMin = "0.5"))
  float KerbStripeLength = 3.0f;

  /** Kerb height in metres (road surface is 0.05 m). */
  UPROPERTY(EditAnywhere, Category = "Track|Kerbs", meta = (ClampMin = "0.02"))
  float KerbHeight = 0.08f;

  // ---------------------------------------------------------------- markings

  UPROPERTY(EditAnywhere, Category = "Track|Markings")
  bool bBuildEdgeLines = true;

  UPROPERTY(EditAnywhere, Category = "Track|Markings", meta = (ClampMin = "0.05"))
  float EdgeLineWidth = 0.3f;

  /** Colour of the edge lines (yellow like the reference picture). */
  UPROPERTY(EditAnywhere, Category = "Track|Markings")
  FLinearColor EdgeLineColor = FLinearColor(0.9f, 0.6f, 0.0f);

  UPROPERTY(EditAnywhere, Category = "Track|Markings")
  bool bBuildCenterLine = true;

  UPROPERTY(EditAnywhere, Category = "Track|Markings", meta = (ClampMin = "0.05"))
  float CenterLineWidth = 0.2f;

  UPROPERTY(EditAnywhere, Category = "Track|Markings", meta = (ClampMin = "0.5"))
  float CenterDashLength = 3.0f;

  UPROPERTY(EditAnywhere, Category = "Track|Markings", meta = (ClampMin = "0.5"))
  float CenterDashGap = 6.0f;

  /** Chequered start/finish line at the first spline point. */
  UPROPERTY(EditAnywhere, Category = "Track|Markings")
  bool bBuildStartLine = true;

  /** Size of one chequer square in metres. */
  UPROPERTY(EditAnywhere, Category = "Track|Markings", meta = (ClampMin = "0.25"))
  float CheckerSize = 1.0f;

  /** Number of chequer rows in the start/finish band. */
  UPROPERTY(EditAnywhere, Category = "Track|Markings", meta = (ClampMin = "1"))
  int32 CheckerRows = 3;

  /** White border strip before and after the chequered band, in metres (0 = none). */
  UPROPERTY(EditAnywhere, Category = "Track|Markings", meta = (ClampMin = "0"))
  float StartLineBorder = 0.5f;

  /** White "<<<" arrows after the start line showing the driving direction. */
  UPROPERTY(EditAnywhere, Category = "Track|Markings")
  bool bBuildChevrons = true;

  UPROPERTY(EditAnywhere, Category = "Track|Markings", meta = (ClampMin = "0"))
  int32 ChevronCount = 6;

  /** Distance between chevrons in metres. */
  UPROPERTY(EditAnywhere, Category = "Track|Markings", meta = (ClampMin = "1"))
  float ChevronSpacing = 3.0f;

  /** Chevron arms point backwards; flip if they show the wrong driving direction. */
  UPROPERTY(EditAnywhere, Category = "Track|Markings")
  bool bReverseDirection = false;

  // ---------------------------------------------------------------- grass

  /** Green grass verge outside the kerbs on both sides. */
  UPROPERTY(EditAnywhere, Category = "Track|Grass")
  bool bBuildGrass = true;

  /** Grass width in metres (each side). */
  UPROPERTY(EditAnywhere, Category = "Track|Grass", meta = (ClampMin = "0.5"))
  float GrassWidth = 5.0f;

  UPROPERTY(EditAnywhere, Category = "Track|Grass")
  FLinearColor GrassColor = FLinearColor(0.12f, 0.35f, 0.03f);

  // ---------------------------------------------------------------- walls

  UPROPERTY(EditAnywhere, Category = "Track|Walls")
  bool bBuildWalls = true;

  /** Gap between kerb and wall in metres (run-off area). */
  UPROPERTY(EditAnywhere, Category = "Track|Walls", meta = (ClampMin = "0"))
  float WallGap = 1.0f;

  UPROPERTY(EditAnywhere, Category = "Track|Walls", meta = (ClampMin = "0.05"))
  float WallThickness = 0.5f;

  UPROPERTY(EditAnywhere, Category = "Track|Walls", meta = (ClampMin = "0.1"))
  float WallHeight = 1.0f;

  /** Optional: overrides the wall colour (red/white kerb colours are used otherwise). */
  UPROPERTY(EditAnywhere, Category = "Track|Walls")
  UMaterialInterface *WallMaterial = nullptr;

private:
  bool LoadCenterlineCsv();

  UMaterialInterface *MakeColor(const FLinearColor &Color, UMaterialInterface *Override);

  /** Spline mesh between two spline points (follows the curve exactly). */
  void AddSegment(int32 Index, const FVector2D &Scale, const FVector2D &Offset,
                  UMaterialInterface *Material, bool bCollision);

  /** Spline mesh between two distances along the spline (cm). */
  void AddStrip(float StartDistance, float EndDistance, const FVector2D &Scale,
                const FVector2D &Offset, UMaterialInterface *Material, bool bCollision);

  /** Flat block placed relative to the spline at a distance (cm), offsets in cm. */
  void AddFlatBlock(float Distance, float SideOffset, float UpOffset, float YawDegrees,
                    const FVector &ScaleMetres, UMaterialInterface *Material);
};
