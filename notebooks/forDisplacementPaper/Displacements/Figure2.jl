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

fig = Figure(size=(1000,1000), fontsize=18)
axes = Axis[]
individualLetters = string.(Char.(UInt8.(collect(97:97+26-1))))
subfigureLabels = [L"%$(i)" for i in individualLetters]

ordering = sortperm(radiiSystemCOM_ablated)

for (k,row) in enumerate(ordering[1:9])

    grd = GridLayout(fig[fldmod1(k,3)...])
    ablatedCell = df[row, :i]
    importedDataAblated = load(datadir("displacementFields", dateString, "$(dateString)_Ablated$(ablatedCell).jld2");
                    typemap=Dict("VertexModel.../VertexModelContainers.jl.VertexModelContainers.MatricesContainer" => MatricesContainer, 
                                "VertexModel.../VertexModelContainers.jl.VertexModelContainers.ParametersContainer" => ParametersContainer
                    )
                )
    @unpack Rablated, Aablated, Bablated, Fablated, ablationCOM = importedDataAblated

    radiusVectors = ([cellCentres[i].-ablationCOM for i=1:size(matrices.B,1)])[Not(ablatedCell)]
    radii = norm.(radiusVectors)
    cellCentresAblated = findCellCentresOfMass(Rablated, Aablated, Bablated)
    cellPolygonsAblated = findCellPolygons(Rablated, Aablated, Bablated)
    Δrᵢ = cellCentresAblated.-cellCentres[Not(ablatedCell)]
    ΔrᵢNorm = Δrᵢ.⋅normalize.(radiusVectors)
    θs = atan.(getindex.(radiusVectors, 1), getindex.(radiusVectors, 2))
    ΔrᵢNormFitted = ϕReduced2(θs, radii, Vector(df[row, 2:6]))
    signedLog = sign.(ΔrᵢNorm).*log.(abs.(ΔrᵢNorm).+1.0)
    signedLogFitted = sign.(ΔrᵢNormFitted).*log.(abs.(ΔrᵢNormFitted).+1.0)

    # clims = symmetricLimits(ΔrᵢNorm)
    # climsFitted = symmetricLimits(ΔrᵢNormFitted)
    # climsLog = symmetricLimits(signedLog)
    # climsFittedLog = symmetricLimits(signedLogFitted)
    
    push!(axes, Axis(grd[1, 1], aspect=DataAspect()))    
    for i=1:size(Bablated,1)
        poly!(axes[end], cellPolygonsAblated[i], color=ΔrᵢNorm[i], colormap=:roma, colorrange=symmetricLimits(ΔrᵢNorm), strokewidth=1, strokecolor=(:black,0.1))
    end
    push!(axes, Axis(grd[1, 2], aspect=DataAspect()))
    for i=1:size(Bablated,1)
        poly!(axes[end], cellPolygonsAblated[i], color=ΔrᵢNormFitted[i], colormap=:roma, colorrange=symmetricLimits(ΔrᵢNormFitted), strokewidth=1, strokecolor=(:black,0.1))
    end
    push!(axes, Axis(grd[2, 1], aspect=DataAspect()))
    for i=1:size(Bablated,1)
        poly!(axes[end], cellPolygonsAblated[i], color=signedLog[i], colormap=:roma, colorrange=symmetricLimits(signedLog), strokewidth=1, strokecolor=(:black,0.1))
    end
    push!(axes, Axis(grd[2, 2], aspect=DataAspect()))
    for i=1:size(Bablated,1)
        poly!(axes[end], cellPolygonsAblated[i], color=signedLogFitted[i], colormap=:roma, colorrange=symmetricLimits(signedLogFitted), strokewidth=1, strokecolor=(:black,0.1))
    end

    Label(grd[2,1:2,Bottom()], subfigureLabels[k])
    Box(grd[1:2,1:2], color=(:white, 0.0), strokecolor=:black, cornerradius = 20)

end

hidedecorations!.(axes)
hidespines!.(axes)

resize_to_layout!(fig)
# display(fig)

dateStringOut = "$(Dates.format(Dates.now(),"yy-mm-dd-HH-MM-SS"))"
save(datadir("displacementFields", dateString, "Figure2.pdf"), fig)


