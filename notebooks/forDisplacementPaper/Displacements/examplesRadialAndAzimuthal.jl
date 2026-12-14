using DrWatson
using DiscreteCalculus
using CairoMakie; CairoMakie.activate!()
using StaticArrays
using VertexModel
using LinearAlgebra
using SparseArrays
using Random
using Colors 
using JLD2
using Dates
using FromFile
using InvertedIndices
using LaTeXStrings
using Printf
using CircularArrays
using StatsBase
using DataFrames
using CSV
@from "$(srcdir("AblateCells.jl"))" using AblateCells
@from "$(srcdir("Stresses.jl"))" using Stresses

include(projectdir("notebooks", "forDisplacementPaper", "setupScript.jl"))  

df = DataFrame(CSV.File(datadir("displacementFields", dateString, "fittingParamsAblationReduced2.csv")))

ordering = sortperm(radiiSystemCOM_all[ablatedCells])[1:12] # Cells ordered by distance from system centre of mass
ablatedCell = ablatedCells[ordering[5]]

fig = Figure(size=(1500,750), fontsize=18)
axes = Axis[]
individualLetters = string.(Char.(UInt8.(collect(97:97+26-1))))
subfigureLabels = [L"%$(i)" for i in individualLetters]

importedDataAblated = load(datadir("displacementFields", dateString, "$(dateString)_Ablated$(ablatedCell).jld2");
                typemap=Dict("VertexModel.../VertexModelContainers.jl.VertexModelContainers.MatricesContainer" => MatricesContainer, 
                            "VertexModel.../VertexModelContainers.jl.VertexModelContainers.ParametersContainer" => ParametersContainer
                )
            )
@unpack Rablated, Aablated, Bablated, Fablated, ablationCOM = importedDataAblated
radiusVectors = ([cellCentres[i].-ablationCOM for i=1:size(matrices.B,1)])[Not(ablatedCell)]
radii = norm.(radiusVectors)
normalisedRadiusVectors = normalize.(radiusVectors)
azimuthalVectors = normalize.([ϵᵢ*r for r in normalisedRadiusVectors])

cellCentresAblated = findCellCentresOfMass(Rablated, Aablated, Bablated)
cellPolygonsAblated = findCellPolygons(Rablated, Aablated, Bablated)
ΔrᵢAblated = cellCentresAblated.-cellCentres[Not(ablatedCell)]
ΔrᵢAblatedNorm = ΔrᵢAblated.⋅normalisedRadiusVectors
signedLogΔrᵢAblated = sign.(ΔrᵢAblatedNorm).*log.(abs.(ΔrᵢAblatedNorm))
push!(axes, Axis(fig[1, 1], aspect=DataAspect()))    
for i=1:size(Bablated,1)
    poly!(axes[end], cellPolygonsAblated[i], color=ΔrᵢAblatedNorm[i], colormap=:bam, colorrange=symmetricLimits(ΔrᵢAblatedNorm), strokewidth=1, strokecolor=(:black,0.1))
end
Colorbar(fig[1,2], colormap=:bam, colorrange=symmetricLimits(ΔrᵢAblatedNorm), height=Relative(0.7), label=L"\Delta r_i")
Label(fig[1,1,Bottom()], popfirst!(subfigureLabels), fontsize=24)
push!(axes, Axis(fig[1, 3], aspect=DataAspect()))    
for i=1:size(Bablated,1)
    poly!(axes[end], cellPolygonsAblated[i], color=signedLogΔrᵢAblated[i], colormap=:bam, colorrange=symmetricLimits(signedLogΔrᵢAblated), strokewidth=1, strokecolor=(:black,0.1))
end
Colorbar(fig[1,4], colormap=:bam, colorrange=symmetricLimits(signedLogΔrᵢAblated), height=Relative(0.7), label=L"\log_{10}\left(\Delta r_i\right)")
Label(fig[1,3,Bottom()], popfirst!(subfigureLabels), fontsize=24)

ΔrᵢAblatedAzimuthal = ΔrᵢAblated.⋅azimuthalVectors
signedLogΔrᵢAblatedAzimuthal = sign.(ΔrᵢAblatedAzimuthal).*log.(abs.(ΔrᵢAblatedAzimuthal))
push!(axes, Axis(fig[1, 5], aspect=DataAspect()))    
for i=1:size(Bablated,1)
    poly!(axes[end], cellPolygonsAblated[i], color=ΔrᵢAblatedAzimuthal[i], colormap=:bam, colorrange=symmetricLimits(ΔrᵢAblatedAzimuthal), strokewidth=1, strokecolor=(:black,0.1))
end
Colorbar(fig[1,6], colormap=:bam, colorrange=symmetricLimits(ΔrᵢAblatedAzimuthal), height=Relative(0.7), label=L"\Delta \phi_i")
Label(fig[1,5,Bottom()], popfirst!(subfigureLabels), fontsize=24)
push!(axes, Axis(fig[1, 7], aspect=DataAspect()))    
for i=1:size(Bablated,1)
    poly!(axes[end], cellPolygonsAblated[i], color=signedLogΔrᵢAblatedAzimuthal[i], colormap=:bam, colorrange=symmetricLimits(signedLogΔrᵢAblatedAzimuthal), strokewidth=1, strokecolor=(:black,0.1))
end
Colorbar(fig[1,8], colormap=:bam, colorrange=symmetricLimits(signedLogΔrᵢAblatedAzimuthal), height=Relative(0.7), label=L"\log_{10}\left(\Delta \phi_i\right)")
Label(fig[1,7,Bottom()], popfirst!(subfigureLabels), fontsize=24)








importedDataDivided = load(datadir("displacementFields", dateString, "$(dateString)_Divided$(ablatedCell).jld2");
                typemap=Dict("VertexModel.../VertexModelContainers.jl.VertexModelContainers.MatricesContainer" => MatricesContainer, 
                            "VertexModel.../VertexModelContainers.jl.VertexModelContainers.ParametersContainer" => ParametersContainer
                )
            )
@unpack Rdivided, Adivided, Bdivided, Fdivided, divisionCOM = importedDataDivided
radiusVectors = ([cellCentres[i].-divisionCOM for i=1:size(matrices.B,1)])
radii = norm.(radiusVectors)
normalisedRadiusVectors = normalize.(radiusVectors)
azimuthalVectors = normalize.([ϵᵢ*r for r in normalisedRadiusVectors])

cellCentresDivided = findCellCentresOfMass(Rdivided, Adivided, Bdivided)
cellPolygonsDivided = findCellPolygons(Rdivided, Adivided, Bdivided)
ΔrᵢDivided = cellCentresDivided[1:end-1].-cellCentres
ΔrᵢDividedNorm = ΔrᵢDivided.⋅normalisedRadiusVectors
signedLogΔrᵢDivided = sign.(ΔrᵢDividedNorm).*log.(abs.(ΔrᵢDividedNorm))
push!(axes, Axis(fig[2, 1], aspect=DataAspect()))    
for i=1:size(Bdivided,1)
    if i==ablatedCell||i==size(Bdivided,1)
        poly!(axes[end], cellPolygonsDivided[i], color=(:black,0.1), strokewidth=1, strokecolor=(:black,0.1))
    else
        poly!(axes[end], cellPolygonsDivided[i], color=ΔrᵢDividedNorm[i], colormap=:bam, colorrange=symmetricLimits(ΔrᵢDividedNorm[Not(ablatedCell)]), strokewidth=1, strokecolor=(:black,0.1))
    end
end
Colorbar(fig[2,2], colormap=:bam, colorrange=symmetricLimits(ΔrᵢDividedNorm[Not(ablatedCell)]), height=Relative(0.7), label=L"\Delta r_i")
Label(fig[2,1,Bottom()], popfirst!(subfigureLabels), fontsize=24)
push!(axes, Axis(fig[2, 3], aspect=DataAspect()))    
for i=1:size(Bdivided,1)
    if i==ablatedCell||i==size(Bdivided,1)
        poly!(axes[end], cellPolygonsDivided[i], color=(:black,0.1), strokewidth=1, strokecolor=(:black,0.1))
    else
        poly!(axes[end], cellPolygonsDivided[i], color=signedLogΔrᵢDivided[i], colormap=:bam, colorrange=symmetricLimits(signedLogΔrᵢDivided[Not(ablatedCell)]), strokewidth=1, strokecolor=(:black,0.1))
    end
end
Colorbar(fig[2,4], colormap=:bam, colorrange=symmetricLimits(signedLogΔrᵢDivided[Not(ablatedCell)]), height=Relative(0.7), label=L"\log_{10}\left(\Delta r_i\right)")
Label(fig[2,3,Bottom()], popfirst!(subfigureLabels), fontsize=24)

ΔrᵢDividedAzimuthal = ΔrᵢDivided.⋅azimuthalVectors
signedLogΔrᵢDividedAzimuthal = sign.(ΔrᵢDividedAzimuthal).*log.(abs.(ΔrᵢDividedAzimuthal))
push!(axes, Axis(fig[2, 5], aspect=DataAspect()))    
for i=1:size(Bdivided,1)
    if i==ablatedCell||i==size(Bdivided,1)
        poly!(axes[end], cellPolygonsDivided[i], color=(:black,0.1), strokewidth=1, strokecolor=(:black,0.1))
    else
        poly!(axes[end], cellPolygonsDivided[i], color=ΔrᵢDividedAzimuthal[i], colormap=:bam, colorrange=symmetricLimits(ΔrᵢDividedAzimuthal[Not(ablatedCell)]), strokewidth=1, strokecolor=(:black,0.1))
    end
end
Colorbar(fig[2,6], colormap=:bam, colorrange=symmetricLimits(ΔrᵢDividedAzimuthal[Not(ablatedCell)]), height=Relative(0.7), label=L"\Delta \phi_i")
Label(fig[2,5,Bottom()], popfirst!(subfigureLabels), fontsize=24)
push!(axes, Axis(fig[2, 7], aspect=DataAspect()))    
for i=1:size(Bdivided,1)
    if i==ablatedCell||i==size(Bdivided,1)
        poly!(axes[end], cellPolygonsDivided[i], color=(:black,0.1), strokewidth=1, strokecolor=(:black,0.1))
    else
        poly!(axes[end], cellPolygonsDivided[i], color=signedLogΔrᵢDividedAzimuthal[i], colormap=:bam, colorrange=symmetricLimits(signedLogΔrᵢDividedAzimuthal[Not(ablatedCell)]), strokewidth=1, strokecolor=(:black,0.1))
    end
end
Colorbar(fig[2,8], colormap=:bam, colorrange=symmetricLimits(signedLogΔrᵢDividedAzimuthal[Not(ablatedCell)]), height=Relative(0.7), label=L"\log_{10}\left(\Delta \phi_i\right)")
Label(fig[2,7,Bottom()], popfirst!(subfigureLabels), fontsize=24)

Label(fig[1,1,Left()], "Ablation", rotation=π/2, fontsize=24)
Label(fig[2,1,Left()], "Division", rotation=π/2, fontsize=24)
Label(fig[1,1:4,Top()], "Radial displacement", fontsize=24)
Label(fig[1,5:8,Top()], "Azimuthal displacement", fontsize=24)

hidedecorations!.(axes)
hidespines!.(axes)

# colsize!(fig.layout, 0, Relative(0.01))
# rowsize!(fig.layout, 0, Relative(0.005))

resize_to_layout!(fig)
display(fig)

save(datadir("displacementFields", dateString, "displacementFieldExampleSingle.pdf"), fig)

