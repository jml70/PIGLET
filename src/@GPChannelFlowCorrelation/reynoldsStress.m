function [uiuj, aiaj] = reynoldsStress(obj, x)
    arguments
        obj         (1,1)   GPChannelFlowCorrelation
        x           (3,:)   double
    end
    %% find Reynolds stress tensor uiuj(x1')
    basis       = obj.splinebasis(x(1,:), 0);
    uiuj        = tensorprod(full(basis), obj.alphaUU, 2, 1);
    % uiuj is of size (n_points,3,3)
    
    %% find acceleration tensor aiaj(x')
    % zeros for now
    if nargout>1
        aiaj    = zeros(size(uiuj));
    end
end
