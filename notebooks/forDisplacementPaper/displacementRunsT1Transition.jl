using DrWatson
using DiscreteCalculus
using CairoMakie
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
using Dates 
using CircularArrays
using OrdinaryDiffEq
using Printf
using DiffEqCallbacks

@from "$(srcdir("Stresses.jl"))" using Stresses
@from "$(srcdir("T1Transition.jl"))" using T1Transition

deNovoSystem = false

γ_in = 0.2
L₀_in = 3.0

if deNovoSystem

    integ0 = vertexModel(abstol = 1e-8,
                    reltol = 1e-8,
                    nRows=5,
                    nCycles=6,
                    pressureExternal=0.0,
                    γ = γ_in,
                    L₀ = L₀_in,
                    energyModel = "quadratic",
                    divisionToggle=1,
                    printToggle=1,
                    outputToggle=1,
                    frameDataToggle=0,
                    frameImageToggle=0,
                    videoToggle=0,
                    vertexWeighting = 0,
                    # setRandomSeed=123,                                
                )

    R0 = reinterpret(SVector{2,Float64}, integ0.u) 
    (params0, matrices0) = integ0.p
    
    integ1 = vertexModel(abstol = 1e-8,
                        reltol = 1e-8,
                        sstol = 1e-5,
                        termSteadyState=true,                        
                        initialSystem="argument",
                        R_in=R0,
                        A_in=matrices0.A,
                        B_in=matrices0.B,
                        pressureExternal=0.0,
                        γ = params0.γ,
                        L₀ = params0.L₀,
                        energyModel = "quadratic",
                        divisionToggle=0,                        
                        printToggle=1,
                        outputToggle=1,
                        frameDataToggle=0,
                        frameImageToggle=0,
                        videoToggle=0,    
                        vertexWeighting = 0,                   
                    )

    dateString = "$(Dates.format(Dates.now(),"yy-mm-dd-HH-MM-SS"))"
    !isdir(datadir("displacementFields", dateString)) ? mkpath(datadir("displacementFields", dateString)) : nothing 
    R = reinterpret(SVector{2,Float64}, integ1.u)
    params = integ1.p[1]
    matrices = integ1.p[2]
    jldsave(datadir("displacementFields", dateString, "$(dateString)_InitialSystem.jld2"); 
                R,
                params,
                matrices
            )
else
    # dateString = "26-06-05-15-08-01"
    # dateString = "26-06-19-08-32-27"
    # dateString = "26-07-07-16-49-05"
    # dateString = "26-06-19-08-32-27"
    # dateString = "26-08-27-12-48-37"
    dateString = "26-08-27-12-48-37_2"
    dataDict = load(datadir("displacementFields", dateString, "$(dateString)_InitialSystem.jld2");
                    typemap=Dict("VertexModel.../VertexModelContainers.jl.VertexModelContainers.MatricesContainer" => MatricesContainer, 
                                "VertexModel.../VertexModelContainers.jl.VertexModelContainers.ParametersContainer" => ParametersContainer
                    )
                )
    # Import system data
    @unpack R, params, matrices = dataDict
end

𝐜ⱼ = findEdgeMidpoints(R, matrices.A)

𝐡 = hNetwork(R, matrices.A, matrices.B, matrices.F)
# Stress tensors 
σᵢ = σ(R, matrices.A, matrices.B, 𝐡)
# Deviatoric stress 
σDᵢ = [σᵢ[i] .- 0.5*tr(σᵢ[i]) for i=1:size(matrices.B,1)]
σDSᵢ = 0.5.*(σDᵢ .+ transpose.(σDᵢ))
# ~\ref{eq:shearstressexact}
ζᵢ = [sqrt(-det(σDSᵢ[i])) for i=1:size(matrices.B,1)]
p_eff = -0.5.*cocurlᶜ(R, matrices.A, matrices.B, 𝐡)

systemCOM = sum(R)./size(matrices.B,1)
radii = norm.([𝐜.-systemCOM for 𝐜 in 𝐜ⱼ])

peripheralEdges = findPeripheralEdges(matrices.B)
peripheralEdgeIndices = findall(x->x!=0, peripheralEdges)
internalEdges = peripheralEdges.==0

orderedByRadius = sortperm(radii[internalEdges])
# orderedByPeff = sortperm(p_eff[internalCells]; rev=true)

for j in rand(findall(x->x==1, internalEdges), 12)
    @show j
    if isfile(datadir("displacementFields", dateString, "$(dateString)_T1_$(j).jld2"))
        # skip
    elseif j∈peripheralEdgeIndices
        # skip
    else
        println("Edge $j T1")
        Rtmp, Atmp, Btmp = t1Transition!(R, matrices.A, matrices.B, [j], ϵᵢ)

        integT1 = vertexModel(abstol = 1e-8,
                        reltol = 1e-8,
                        sstol = 1e-5,
                        termSteadyState=true,                        
                        initialSystem="argument",
                        # nCycles=0.5,
                        R_in=Rtmp,
                        A_in=Atmp,
                        B_in=Btmp,
                        pressureExternal=0.0,
                        γ = params.γ,
                        L₀ = params.L₀,
                        energyModel = "quadratic",
                        divisionToggle=0,                        
                        printToggle=1,
                        outputToggle=1,
                        frameDataToggle=0,
                        frameImageToggle=0,
                        videoToggle=0,
                        vertexWeighting = 0,
                    )
                        
        paramsT1, matricesT1 = integT1.p
        R_T1 = reinterpret(SVector{2,Float64}, integT1.u)
        A_T1 = matricesT1.A
        B_T1 = matricesT1.B
        F_T1 = matricesT1.F
        # Fmax = maximum(norm.(sum(Fablated, dims=2)))
        # @show Fmax
        T1COM = 𝐜ⱼ[j] 
        jldsave(datadir("displacementFields", dateString, "$(dateString)_T1_$(j).jld2"); 
            R_T1,
            A_T1, 
            B_T1, 
            F_T1, 
            T1COM,
        )
    end
    
end
