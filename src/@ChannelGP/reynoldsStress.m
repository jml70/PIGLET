function [uiuj] = reynoldsStress(obj, x)
    % reynoldsStress(x)
    % return Reynolds stress tensor at locations x based
    % on single point estimates
    % 
    % Input:
    %   x       (3, P)      locations to evaluate Reynolds stress tensor
    % Output:
    %   uiuj    (P, 3, 3)   Reynolds stress tensor
    arguments
        obj         (1,1)   ChannelGP
        x           (3,:)   double
    end
    %% find Reynolds stress tensor uiuj(x1')
    basis       = obj.splinebasis(x(1,:), 0);
    uiuj        = tensorprod(full(basis), obj.alphaUU, 2, 1);
    % uiuj is of size (P,3,3)
end
