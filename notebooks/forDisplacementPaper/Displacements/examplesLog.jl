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

fig = Figure(size=(1000,666), fontsize=12)
axes = Axis[]
individualLetters = string.(Char.(UInt8.(collect(97:97+26-1))))
subfigureLabels = [L"%$(i)" for i in individualLetters]

ordering = sortperm(radii_all[ablatedCells])[1:12]

# for (k, ablatedCell) in enumerate(rand(ablatedCells, 12))
for (k, ablatedCell) in enumerate(ablatedCells[ordering])

    row = findfirst(x->x==k, df[!,:i])

    grd = GridLayout(fig[fldmod1(k,4)...])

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
    
    clims = symmetricLimits(ΔrᵢNorm)
    signedLog = sign.(ΔrᵢNorm).*log.(abs.(ΔrᵢNorm))
    climsLog = symmetricLimits(signedLog)
    
    push!(axes, Axis(grd[1, 1], aspect=DataAspect()))    
    for i=1:size(Bablated,1)
        poly!(axes[end], cellPolygonsAblated[i], color=signedLog[i], colormap=:bam, colorrange=climsLog, strokewidth=1, strokecolor=(:black,0.1))
    end
    
    # Label(grd[3,1], subfigureLabels[k])
    # Box(grd[1:2,1], color=(:white, 0.0), strokecolor=:black, cornerradius = 20)

end

hidedecorations!.(axes)
hidespines!.(axes)

resize_to_layout!(fig)
display(fig)

save(datadir("displacementFields", dateString, "displacementFieldExamplesLog.pdf"), fig)

