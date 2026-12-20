#include "TrackGenerator.h"

#include "Components/SplineComponent.h"
#include "Components/SplineMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialInterface.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

namespace
{
  // Vertical layout (cm). The road block is 10 cm thick and centred on the spline,
  // so its top surface is at +5 cm. Markings sit just above it.
  constexpr float RoadThickness = 0.1f;   // m (block scale)
  constexpr float MarkingThickness = 0.01f; // m (block scale)
  constexpr float MarkingZ = 5.6f;        // cm, centre of a 1 cm marking on top of the road
}

ATrackGenerator::ATrackGenerator()
{
  PrimaryActorTick.bCanEverTick = false;

  TrackSpline = CreateDefaultSubobject<USplineComponent>(TEXT("TrackSpline"));
  RootComponent = TrackSpline;
}

void ATrackGenerator::OnConstruction(const FTransform &Transform)
{
  Super::OnConstruction(Transform);

  // ------------------------------------------------------------------ spline
  if (bBuildCircle)
  {
    TrackSpline->ClearSplinePoints(false);
    for (int32 i = 0; i < NumPoints; ++i)
    {
      const float Angle = 2.f * PI * static_cast<float>(i) / static_cast<float>(NumPoints);
      TrackSpline->AddSplinePoint(
          FVector(Radius * FMath::Cos(Angle), Radius * FMath::Sin(Angle), 0.f),
          ESplineCoordinateSpace::Local,
          false);
    }
  }
  else if (!CenterlineCsv.FilePath.IsEmpty())
  {
    LoadCenterlineCsv();
  }
  TrackSpline->SetClosedLoop(bClosedLoop, false);
  TrackSpline->UpdateSpline();

  if (BlockMesh == nullptr)
  {
    return;
  }

  // --------------------------------------------------------------- materials
  UMaterialInterface *Asphalt = MakeColor(AsphaltColor, RoadMaterial);
  UMaterialInterface *Red = MakeColor(KerbRedColor, ColorMaterial ? nullptr : WallMaterial);
  UMaterialInterface *White = MakeColor(WhiteColor, nullptr);
  UMaterialInterface *Black = MakeColor(BlackColor, nullptr);
  UMaterialInterface *Yellow = MakeColor(EdgeLineColor, nullptr);
  UMaterialInterface *Grass = MakeColor(GrassColor, nullptr);

  const int32 NumSplinePoints = TrackSpline->GetNumberOfSplinePoints();
  const int32 NumSegments = bClosedLoop ? NumSplinePoints : NumSplinePoints - 1;
  const float Length = TrackSpline->GetSplineLength(); // cm
  const float HalfRoad = RoadWidth * 50.f;            // cm
  const float KerbOuter = HalfRoad + (bBuildKerbs ? KerbWidth * 100.f : 0.f);

  // -------------------------------------------------------------------- road
  for (int32 i = 0; i < NumSegments; ++i)
  {
    AddSegment(i, FVector2D(RoadWidth, RoadThickness), FVector2D::ZeroVector, Asphalt, true);
  }

  // ------------------------------------------------------------------- kerbs
  if (bBuildKerbs && Length > 0.f)
  {
    // Even number of stripes so red/white keeps alternating across the start line.
    int32 NumStripes = FMath::Max(2, FMath::RoundToInt(Length / (KerbStripeLength * 100.f)));
    if (bClosedLoop && (NumStripes % 2) != 0)
    {
      ++NumStripes;
    }
    const float Stripe = Length / NumStripes;
    const float Side = HalfRoad + KerbWidth * 50.f;
    const float Up = KerbHeight * 50.f; // bottom on the ground, top at KerbHeight
    const FVector2D Scale(KerbWidth, KerbHeight);
    for (int32 k = 0; k < NumStripes; ++k)
    {
      UMaterialInterface *Mat = (k % 2 == 0) ? Red : White;
      const float D0 = k * Stripe;
      const float D1 = (k + 1) * Stripe;
      AddStrip(D0, D1, Scale, FVector2D(Side, Up), Mat, true);
      AddStrip(D0, D1, Scale, FVector2D(-Side, Up), Mat, true);
    }
  }

  // ------------------------------------------------------------------- grass
  const float GrassSpan = bBuildGrass ? GrassWidth * 100.f : 0.f; // cm, each side
  if (bBuildGrass)
  {
    // 4 cm thick, top at +2 cm: just below the road surface (+5 cm), on top of the floor.
    const float Side = KerbOuter + GrassSpan * 0.5f;
    const FVector2D Scale(GrassWidth, 0.04f);
    for (int32 i = 0; i < NumSegments; ++i)
    {
      AddSegment(i, Scale, FVector2D(Side, 0.f), Grass, true);
      AddSegment(i, Scale, FVector2D(-Side, 0.f), Grass, true);
    }
  }

  // -------------------------------------------------------------- edge lines
  if (bBuildEdgeLines)
  {
    const float Side = HalfRoad - EdgeLineWidth * 50.f - 10.f; // 10 cm inside the asphalt edge
    const FVector2D Scale(EdgeLineWidth, MarkingThickness);
    for (int32 i = 0; i < NumSegments; ++i)
    {
      AddSegment(i, Scale, FVector2D(Side, MarkingZ), Yellow, false);
      AddSegment(i, Scale, FVector2D(-Side, MarkingZ), Yellow, false);
    }
  }

  // ----------------------------------------------------- start line + arrows
  const float Checker = CheckerSize * 100.f;
  const float Border = StartLineBorder * 100.f;
  const int32 Rows = FMath::Max(1, CheckerRows);
  const float BandLength = bBuildStartLine ? Rows * Checker + 2.f * Border : 0.f;
  const float StartZoneEnd = BandLength +
                             (bBuildChevrons ? 400.f + ChevronCount * ChevronSpacing * 100.f : 0.f) + 200.f;

  if (bBuildStartLine)
  {
    const int32 Columns = FMath::Max(2, FMath::FloorToInt(RoadWidth / CheckerSize));
    const float Cell = RoadWidth * 100.f / Columns; // fill the full width exactly
    if (Border > 0.f)
    {
      // Solid white strips before and after the chequered rows.
      const FVector BorderScale(StartLineBorder, RoadWidth, MarkingThickness);
      AddFlatBlock(Border * 0.5f, 0.f, MarkingZ, 0.f, BorderScale, White);
      AddFlatBlock(Border + Rows * Checker + Border * 0.5f, 0.f, MarkingZ, 0.f, BorderScale, White);
    }
    for (int32 Row = 0; Row < Rows; ++Row)
    {
      for (int32 Col = 0; Col < Columns; ++Col)
      {
        const float Along = Border + (Row + 0.5f) * Checker;
        const float Side = -HalfRoad + (Col + 0.5f) * Cell;
        AddFlatBlock(Along, Side, MarkingZ, 0.f,
                     FVector(CheckerSize, Cell / 100.f, MarkingThickness),
                     ((Row + Col) % 2 == 0) ? White : Black);
      }
    }
  }

  if (bBuildChevrons && ChevronCount > 0)
  {
    const float Sign = bReverseDirection ? -1.f : 1.f;
    const float ArmLength = FMath::Min(RoadWidth * 0.25f, 3.0f); // m
    const float ArmAngle = 35.f;                                // degrees from the driving direction
    const float CosA = FMath::Cos(FMath::DegreesToRadians(ArmAngle));
    const float SinA = FMath::Sin(FMath::DegreesToRadians(ArmAngle));
    const float FirstTip = BandLength + 400.f;
    for (int32 k = 0; k < ChevronCount; ++k)
    {
      const float Tip = FirstTip + k * ChevronSpacing * 100.f;
      // Each arm goes from the tip backwards and sideways, so the pair forms ">" pointing forward.
      const float AlongCentre = Tip - Sign * CosA * ArmLength * 50.f;
      const float SideCentre = SinA * ArmLength * 50.f;
      const float Yaw = FMath::RadiansToDegrees(FMath::Atan2(SinA, -Sign * CosA));
      const FVector Scale(ArmLength, 0.4f, MarkingThickness);
      AddFlatBlock(AlongCentre, SideCentre, MarkingZ, Yaw, Scale, White);
      AddFlatBlock(AlongCentre, -SideCentre, MarkingZ, -Yaw, Scale, White);
    }
  }

  // ------------------------------------------------------------- centre line
  if (bBuildCenterLine && Length > 0.f)
  {
    const float Dash = CenterDashLength * 100.f;
    const float Period = (CenterDashLength + CenterDashGap) * 100.f;
    const FVector2D Scale(CenterLineWidth, MarkingThickness);
    for (float D = StartZoneEnd; D + Dash <= Length - 300.f; D += Period)
    {
      AddStrip(D, D + Dash, Scale, FVector2D(0.f, MarkingZ), White, false);
    }
  }

  // ------------------------------------------------------------------- walls
  if (bBuildWalls)
  {
    const float Side = KerbOuter + FMath::Max(GrassSpan, WallGap * 100.f) + WallThickness * 50.f;
    const float Up = WallHeight * 50.f; // stands on the ground
    const FVector2D Scale(WallThickness, WallHeight);
    for (int32 i = 0; i < NumSegments; ++i)
    {
      UMaterialInterface *Mat = WallMaterial ? WallMaterial : ((i % 2 == 0) ? Red : White);
      AddSegment(i, Scale, FVector2D(Side, Up), Mat, true);
      AddSegment(i, Scale, FVector2D(-Side, Up), Mat, true);
    }
  }
}

UMaterialInterface *ATrackGenerator::MakeColor(const FLinearColor &Color, UMaterialInterface *Override)
{
  if (Override != nullptr)
  {
    return Override;
  }
  if (ColorMaterial == nullptr)
  {
    return nullptr; // default material
  }
  UMaterialInstanceDynamic *Mid = UMaterialInstanceDynamic::Create(ColorMaterial, this);
  Mid->SetVectorParameterValue(TEXT("Color"), Color);
  return Mid;
}

void ATrackGenerator::AddSegment(int32 Index, const FVector2D &Scale, const FVector2D &Offset,
                                 UMaterialInterface *Material, bool bCollision)
{
  FVector StartPos, StartTangent, EndPos, EndTangent;
  TrackSpline->GetLocationAndTangentAtSplinePoint(Index, StartPos, StartTangent, ESplineCoordinateSpace::Local);
  TrackSpline->GetLocationAndTangentAtSplinePoint(Index + 1, EndPos, EndTangent, ESplineCoordinateSpace::Local);

  USplineMeshComponent *Mesh = NewObject<USplineMeshComponent>(this);
  Mesh->CreationMethod = EComponentCreationMethod::UserConstructionScript;
  Mesh->SetMobility(EComponentMobility::Movable);
  Mesh->SetupAttachment(TrackSpline);
  Mesh->SetStaticMesh(BlockMesh);
  Mesh->SetStartAndEnd(StartPos, StartTangent, EndPos, EndTangent, false);
  Mesh->SetStartScale(Scale, false);
  Mesh->SetEndScale(Scale, false);
  Mesh->SetStartOffset(Offset, false);
  Mesh->SetEndOffset(Offset, false);
  if (Material != nullptr)
  {
    Mesh->SetMaterial(0, Material);
  }
  Mesh->SetCollisionEnabled(bCollision ? ECollisionEnabled::QueryAndPhysics : ECollisionEnabled::NoCollision);
  Mesh->RegisterComponent();
  Mesh->UpdateMesh();
}

void ATrackGenerator::AddStrip(float StartDistance, float EndDistance, const FVector2D &Scale,
                               const FVector2D &Offset, UMaterialInterface *Material, bool bCollision)
{
  const float Length = TrackSpline->GetSplineLength();
  EndDistance = FMath::Min(EndDistance, Length);
  const float Span = EndDistance - StartDistance;
  if (Span <= 1.f)
  {
    return;
  }

  const ESplineCoordinateSpace::Type Space = ESplineCoordinateSpace::Local;
  const FVector StartPos = TrackSpline->GetLocationAtDistanceAlongSpline(StartDistance, Space);
  const FVector EndPos = TrackSpline->GetLocationAtDistanceAlongSpline(EndDistance, Space);
  const FVector StartTangent = TrackSpline->GetDirectionAtDistanceAlongSpline(StartDistance, Space) * Span;
  const FVector EndTangent = TrackSpline->GetDirectionAtDistanceAlongSpline(EndDistance, Space) * Span;

  USplineMeshComponent *Mesh = NewObject<USplineMeshComponent>(this);
  Mesh->CreationMethod = EComponentCreationMethod::UserConstructionScript;
  Mesh->SetMobility(EComponentMobility::Movable);
  Mesh->SetupAttachment(TrackSpline);
  Mesh->SetStaticMesh(BlockMesh);
  Mesh->SetStartAndEnd(StartPos, StartTangent, EndPos, EndTangent, false);
  Mesh->SetStartScale(Scale, false);
  Mesh->SetEndScale(Scale, false);
  Mesh->SetStartOffset(Offset, false);
  Mesh->SetEndOffset(Offset, false);
  if (Material != nullptr)
  {
    Mesh->SetMaterial(0, Material);
  }
  Mesh->SetCollisionEnabled(bCollision ? ECollisionEnabled::QueryAndPhysics : ECollisionEnabled::NoCollision);
  Mesh->RegisterComponent();
  Mesh->UpdateMesh();
}

void ATrackGenerator::AddFlatBlock(float Distance, float SideOffset, float UpOffset, float YawDegrees,
                                   const FVector &ScaleMetres, UMaterialInterface *Material)
{
  const float Length = TrackSpline->GetSplineLength();
  if (Length <= 0.f)
  {
    return;
  }
  Distance = FMath::Fmod(Distance + Length, Length);

  const ESplineCoordinateSpace::Type Space = ESplineCoordinateSpace::Local;
  const FVector Centre = TrackSpline->GetLocationAtDistanceAlongSpline(Distance, Space);
  const FVector Right = TrackSpline->GetRightVectorAtDistanceAlongSpline(Distance, Space);
  FRotator Rotation = TrackSpline->GetRotationAtDistanceAlongSpline(Distance, Space);
  Rotation.Pitch = 0.f;
  Rotation.Roll = 0.f;
  Rotation.Yaw += YawDegrees;

  UStaticMeshComponent *Mesh = NewObject<UStaticMeshComponent>(this);
  Mesh->CreationMethod = EComponentCreationMethod::UserConstructionScript;
  Mesh->SetMobility(EComponentMobility::Movable);
  Mesh->SetupAttachment(TrackSpline);
  Mesh->SetStaticMesh(BlockMesh);
  Mesh->SetRelativeLocationAndRotation(Centre + Right * SideOffset + FVector(0.f, 0.f, UpOffset), Rotation);
  Mesh->SetRelativeScale3D(ScaleMetres); // block is 1 m, so scale = size in metres
  if (Material != nullptr)
  {
    Mesh->SetMaterial(0, Material);
  }
  Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
  Mesh->RegisterComponent();
}

bool ATrackGenerator::LoadCenterlineCsv()
{
  FString Path = CenterlineCsv.FilePath;
  if (FPaths::IsRelative(Path))
  {
    Path = FPaths::ConvertRelativePathToFull(FPaths::ProjectDir(), Path);
  }

  TArray<FString> Lines;
  if (!FFileHelper::LoadFileToStringArray(Lines, *Path))
  {
    UE_LOG(LogTemp, Warning, TEXT("TrackGenerator: cannot read centreline CSV '%s'"), *Path);
    return false;
  }

  TArray<FVector> Points;
  for (const FString &Line : Lines)
  {
    TArray<FString> Cols;
    Line.ParseIntoArray(Cols, TEXT(","), true);
    if (Cols.Num() < 2)
    {
      continue;
    }
    const FString X = Cols[0].TrimStartAndEnd();
    const FString Y = Cols[1].TrimStartAndEnd();
    if (!X.IsNumeric() || !Y.IsNumeric())
    {
      continue; // header or comment line
    }
    // CSV is in metres, same axes as CARLA (x forward, y right). UE uses cm.
    Points.Add(FVector(FCString::Atof(*X) * 100.f, FCString::Atof(*Y) * 100.f, 0.f));
  }

  if (Points.Num() < 3)
  {
    UE_LOG(LogTemp, Warning, TEXT("TrackGenerator: CSV '%s' has fewer than 3 points"), *Path);
    return false;
  }

  TrackSpline->ClearSplinePoints(false);
  const int32 Step = FMath::Max(1, CsvPointStep);
  for (int32 i = 0; i < Points.Num(); i += Step)
  {
    TrackSpline->AddSplinePoint(Points[i], ESplineCoordinateSpace::Local, false);
  }
  UE_LOG(LogTemp, Log, TEXT("TrackGenerator: loaded %d CSV points (%d spline points) from %s"),
         Points.Num(), TrackSpline->GetNumberOfSplinePoints(), *Path);
  return true;
}
