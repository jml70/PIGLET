function [uiuj, aiaj] = reynoldsStress(obj, x)
    arguments
        obj         (1,1)   IsotropicGP
        x           (3,:)   double
    end
    %% find velocity variance
    n_x         = size(x,2);
    uiuj        = repmat(shiftdim(eye(3)*obj.u_var,-1), [n_x 1 1]);
    if nargout > 1
        aiaj    = repmat(shiftdim(eye(3)*obj.a_var,-1), [n_x 1 1]);
    end
    % uiuj is of size (n_points,3,3)
end