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

symmetricLimits(input) = (-maximum(abs.(input)), maximum(abs.(input)))

# data = load(datadir("displacementFields", dateString, "fittingParamsAblation.jld2"))
# @unpack fittingParams, divθs, Peffs_all, ζᵢ, as, bs, cs, ds, es, divθsVec, ablatedCells = data

df = DataFrame(CSV.File(datadir("displacementFields", dateString, "fittingParamsAblationReduced2.csv")))

fig = Figure(size=(1000,1000), fontsize=12)
fig2 = Figure(size=(1000,1000), fontsize=12)
axes = Axis[]
axes2 = Axis[]
individualLetters = string.(Char.(UInt8.(collect(97:97+26-1))))
subfigureLabels = [L"%$(i)" for i in individualLetters]

ordering = sortperm(radii_all[ablatedCells])

for (k,row) in enumerate(ordering[1:15]) #size(df,1)

    grd = GridLayout(fig[fldmod1(k,5)...])
    grd2 = GridLayout(fig2[fldmod1(k,5)...])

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

    clims = symmetricLimits(ΔrᵢNorm)
    climsFitted = symmetricLimits(ΔrᵢNormFitted)
    signedLog = sign.(ΔrᵢNorm).*log.(abs.(ΔrᵢNorm))
    climsLog = symmetricLimits(signedLog)
    signedLogFitted = sign.(ΔrᵢNormFitted).*log.(abs.(ΔrᵢNormFitted))
    climsFittedLog = symmetricLimits(signedLogFitted)
    
    push!(axes, Axis(grd[1, 1], aspect=DataAspect()))    
    for i=1:size(Bablated,1)
        poly!(axes[end], cellPolygonsAblated[i], color=ΔrᵢNorm[i], colormap=:managua, colorrange=clims, strokewidth=1, strokecolor=(:black,0.1))
    end
    push!(axes, Axis(grd[2, 1], aspect=DataAspect()))
    for i=1:size(Bablated,1)
        poly!(axes[end], cellPolygonsAblated[i], color=ΔrᵢNormFitted[i], colormap=:managua, colorrange=climsFitted, strokewidth=1, strokecolor=(:black,0.1))
    end

    push!(axes2, Axis(grd2[1, 1], aspect=DataAspect()))
    for i=1:size(Bablated,1)
        poly!(axes2[end], cellPolygonsAblated[i], color=signedLog[i], colormap=:managua, colorrange=climsLog, strokewidth=1, strokecolor=(:black,0.1))
    end
    push!(axes2, Axis(grd2[2, 1], aspect=DataAspect()))
    for i=1:size(Bablated,1)
        poly!(axes2[end], cellPolygonsAblated[i], color=signedLogFitted[i], colormap=:managua, colorrange=climsFittedLog, strokewidth=1, strokecolor=(:black,0.1))
    end

    # Label(grd[3,1], subfigureLabels[k])
    Box(grd[1:2,1], color=(:white, 0.0), strokecolor=:black, cornerradius = 20)
    Box(grd2[1:2,1], color=(:white, 0.0), strokecolor=:black, cornerradius = 20)

end

hidedecorations!.(axes)
hidedecorations!.(axes2)
hidespines!.(axes)
hidespines!.(axes2)

# resize_to_layout!(fig)
display(fig)
display(fig2)

# dateStringOut = "$(Dates.format(Dates.now(),"yy-mm-dd-HH-MM-SS"))"
# save(datadir("displacementFields", dateString, "fittingPlots$(dateStringOut).pdf"), fig)
save(datadir("displacementFields", dateString, "fittingPlotsAblation2D.pdf"), fig)
save(datadir("displacementFields", dateString, "fittingPlotsAblation2DLog.pdf"), fig2)

