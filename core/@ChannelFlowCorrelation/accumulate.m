function accumulate(obj, correlation)
    % accumulate(correlation)
    % 
    % accumulate data from another two-point correlation model
    % is equivalent to performing addTrainingData with the data
    % used to train the correlation model <correlation>
    %
    % Input:
    %   correlation     (1,1)   TwoPointCorrelation
    arguments
        obj         (1,1) ChannelFlowCorrelation
        correlation (1,1) ChannelFlowCorrelation
    end
    % mean velocity profile training data
    obj.CtY_U = obj.CtY_U + correlation.CtY_U;
    obj.CtC_U = obj.CtC_U + correlation.CtC_U;
    % reynolds stress training data
    obj.CtY_UU = obj.CtY_UU + correlation.CtY_UU;
    obj.CtC_UU = obj.CtC_UU + correlation.CtC_UU;
    % correlation training data
    for i = 1 : obj.n_covar
        obj.CtC_cospectrum{i} = obj.CtC_cospectrum{i} + correlation.CtC_cospectrum{i}; % LHS of least squares fit for correlation for each lag
        obj.CtY_cospectrum{i} = obj.CtY_cospectrum{i} + correlation.CtY_cospectrum{i}; % RHS of least squares fit for correlation for each lag
        obj.CtY_RDF{i}        = obj.CtY_RDF{i}        + correlation.CtY_RDF{i}; % RDF in x1',x1,x2,x3 coordinates for each lag
        obj.CtY_rdf_xx{i}     = obj.CtY_rdf_xx{i}     + correlation.CtY_rdf_xx{i};% RDF in x1',x1 plane for each lag
        obj.RDF_yz{i}         = obj.RDF_yz{i}         + correlation.RDF_yz{i};% RDF in x2-x3 plane for each lag
    end
    obj.nPairsAdded = obj.nPairsAdded + correlation.nPairsAdded;
end
